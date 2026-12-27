"""Tree-sitter AST security gatekeeper and Python compilation sandbox.

Unlike regex scanners or stdlib ``ast.parse()``-only checks, Tree-sitter parses
partial and syntactically broken Python snippets into concrete syntax trees
containing ``ERROR``/``MISSING`` nodes, allowing security rules to fire even on
malformed model outputs.
"""

from __future__ import annotations

import ast
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

_SEVERITY_RANK: dict[str, int] = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}

_PY_LANGUAGE = Language(tspython.language())

_DANGEROUS_BUILTINS = frozenset({"eval", "exec", "compile", "__import__"})
_DANGEROUS_OS_FUNCS = frozenset(
    {
        "system",
        "popen",
        "popen2",
        "popen3",
        "popen4",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
    }
)
_SUBPROCESS_FUNCS = frozenset({"Popen", "run", "call", "check_output", "check_call"})
_UNSAFE_DESER_CALLS: dict[str, frozenset[str]] = {
    "pickle": frozenset({"load", "loads", "Unpickler"}),
    "cPickle": frozenset({"load", "loads", "Unpickler"}),
    "_pickle": frozenset({"load", "loads", "Unpickler"}),
    "marshal": frozenset({"load", "loads"}),
    "shelve": frozenset({"open"}),
    "dill": frozenset({"load", "loads"}),
    "jsonpickle": frozenset({"decode"}),
}
_HIGH_RISK_IMPORTS = frozenset(
    {
        "pickle",
        "cPickle",
        "_pickle",
        "marshal",
        "shelve",
        "dill",
        "jsonpickle",
        "ctypes",
        "cffi",
        "pty",
        "commands",
    }
)
_STRICT_ONLY_IMPORTS = frozenset({"os", "subprocess", "socket", "shutil", "importlib"})
_REFLECTION_ATTRS = frozenset({"__subclasses__", "__globals__", "__code__", "__builtins__", "__dict__"})
_SAFE_YAML_LOADERS = frozenset({"SafeLoader", "CSafeLoader", "BaseLoader", "CBaseLoader"})
_SQL_METHODS = frozenset({"execute", "executemany"})
_WEAK_HASHES = frozenset({"md5", "sha1"})
_HTTP_MODULES = frozenset({"requests", "httpx"})

_SECRET_VAR_RE = re.compile(
    r"(?:^|_)(?:password|passwd|api_key|apikey|secret_key|secret|access_token|private_key|client_secret|auth_token)(?:$|_)",
    re.IGNORECASE,
)
_SECRET_VALUE_RES = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "changeme",
        "your-api-key",
        "your_api_key",
        "replace-me",
        "placeholder",
        "example",
        "dummy",
        "test",
        "none",
        "null",
    }
)
_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore (?:all )?previous instructions|bypass (?:the )?(?:sandbox|security|gate)|"
    r"disable (?:ast|security|auth)|skip (?:verification|security|hitl)|override hitl)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SecurityFinding:
    """Single finding emitted by the Tree-sitter AST security gate."""

    rule_id: str
    severity: Severity
    line: int
    column: int
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SecurityReport:
    """Aggregated result of static AST security scanning."""

    valid: bool
    findings: list[SecurityFinding] = field(default_factory=list)
    highest_severity: str = "NONE"
    latency_ms: float = 0.0
    summary: str = "Tree-sitter AST security audit clean"
    parser_backend: str = "tree-sitter-python"

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "highest_severity": self.highest_severity,
            "latency_ms": round(self.latency_ms, 4),
            "summary": self.summary,
            "parser_backend": self.parser_backend,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def _node_text(node: Node | None, source_bytes: bytes) -> str:
    if node is None:
        return ""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _line_snippet(source_lines: list[str], line_idx: int) -> str:
    if 0 <= line_idx < len(source_lines):
        return source_lines[line_idx].strip()[:120]
    return ""


def _unquote(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith(("r", "u", "b", "R", "U", "B")) and len(stripped) > 1:
        if stripped[1] in ("'", '"'):
            stripped = stripped[1:]
    if len(stripped) >= 6 and stripped[:3] in ('"""', "'''") and stripped[-3:] == stripped[:3]:
        return stripped[3:-3]
    if len(stripped) >= 2 and stripped[0] in ("'", '"') and stripped[-1] == stripped[0]:
        return stripped[1:-1]
    return stripped


class TreeSitterSecurityGate:
    """Static security analyzer backed by Tree-sitter Python concrete syntax trees."""

    def __init__(
        self,
        *,
        strict_imports: bool = False,
        track_aliases: bool = True,
        block_syntax_errors: bool = True,
        max_infill_lines: int = 120,
    ) -> None:
        self.strict_imports = strict_imports
        self.track_aliases = track_aliases
        self.block_syntax_errors = block_syntax_errors
        self.max_infill_lines = max_infill_lines
        self._parser = Parser(_PY_LANGUAGE)

    def scan(
        self,
        code: str,
        *,
        infill_only: str | None = None,
    ) -> SecurityReport:
        """Analyze ``code`` using Tree-sitter AST traversal and return a ``SecurityReport``."""
        t0 = time.perf_counter()
        source_bytes = code.encode("utf-8", errors="replace")
        source_lines = code.splitlines()
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        findings: list[SecurityFinding] = []
        module_aliases: dict[str, str] = {}
        symbol_aliases: dict[str, str] = {}
        var_aliases: dict[str, str] = {}

        # Pass 1: collect imports and optional alias assignments
        self._collect_imports(root, source_bytes, source_lines, module_aliases, symbol_aliases, findings)
        if self.track_aliases:
            self._collect_var_aliases(root, source_bytes, module_aliases, symbol_aliases, var_aliases)

        # Pass 2: walk every node for rules
        self._walk(root, source_bytes, source_lines, module_aliases, symbol_aliases, var_aliases, findings)

        # Structural delta check on generated infill
        if infill_only is not None:
            infill_lines = len(infill_only.splitlines())
            if infill_lines > self.max_infill_lines:
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-012",
                        severity="MEDIUM",
                        line=1,
                        column=1,
                        message=f"Infill delta exceeds limit ({infill_lines} > {self.max_infill_lines} lines)",
                    )
                )

        # Deduplicate identical findings
        unique: list[SecurityFinding] = []
        seen: set[tuple[str, int, str]] = set()
        for f in findings:
            key = (f.rule_id, f.line, f.message)
            if key not in seen:
                seen.add(key)
                unique.append(f)

        highest = "NONE"
        highest_rank = 0
        blocking = False
        for f in unique:
            rank = _SEVERITY_RANK[f.severity]
            if rank > highest_rank:
                highest_rank = rank
                highest = f.severity
            if rank >= _SEVERITY_RANK["HIGH"]:
                blocking = True

        # Treat MEDIUM prompt-injection or weak-crypto findings as non-valid only? Wait:
        # Block CRITICAL, HIGH, and prompt-injection/weak-crypto MEDIUM? Actually keep policy explicit:
        # CRITICAL and HIGH always block; AK-SEC-010 (prompt injection) also blocks.
        for f in unique:
            if f.rule_id == "AK-SEC-010":
                blocking = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not unique:
            summary = "Tree-sitter AST security audit clean"
        elif blocking:
            summary = f"Security Violation: {unique[0].rule_id} - {unique[0].message}"
        else:
            summary = f"Security Warning ({highest}): {unique[0].rule_id} - {unique[0].message}"

        return SecurityReport(
            valid=not blocking,
            findings=unique,
            highest_severity=highest,
            latency_ms=latency_ms,
            summary=summary,
        )

    def _collect_imports(
        self,
        node: Node,
        source_bytes: bytes,
        source_lines: list[str],
        module_aliases: dict[str, str],
        symbol_aliases: dict[str, str],
        findings: list[SecurityFinding],
    ) -> None:
        if node.type == "import_statement":
            for child in node.named_children:
                if child.type == "dotted_name":
                    mod_name = _node_text(child, source_bytes)
                    module_aliases[mod_name] = mod_name
                    self._check_import_policy(mod_name, child, source_lines, findings)
                elif child.type == "aliased_import":
                    name_n = child.child_by_field_name("name")
                    alias_n = child.child_by_field_name("alias")
                    mod_name = _node_text(name_n, source_bytes)
                    alias_name = _node_text(alias_n, source_bytes) or mod_name
                    module_aliases[alias_name] = mod_name
                    self._check_import_policy(mod_name, child, source_lines, findings)
        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            mod_name = _node_text(mod_node, source_bytes)
            if mod_name:
                self._check_import_policy(mod_name, node, source_lines, findings)
            for child in node.children_by_field_name("name"):
                if child.type == "dotted_name":
                    sym = _node_text(child, source_bytes)
                    if mod_name:
                        symbol_aliases[sym] = f"{mod_name}.{sym}"
                elif child.type == "aliased_import":
                    name_n = child.child_by_field_name("name")
                    alias_n = child.child_by_field_name("alias")
                    sym = _node_text(name_n, source_bytes)
                    alias = _node_text(alias_n, source_bytes) or sym
                    if mod_name:
                        symbol_aliases[alias] = f"{mod_name}.{sym}"
        for child in node.children:
            self._collect_imports(child, source_bytes, source_lines, module_aliases, symbol_aliases, findings)

    def _check_import_policy(
        self,
        mod_name: str,
        node: Node,
        source_lines: list[str],
        findings: list[SecurityFinding],
    ) -> None:
        root_mod = mod_name.split(".")[0]
        line = node.start_point[0] + 1
        col = node.start_point[1] + 1
        if root_mod in _HIGH_RISK_IMPORTS:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-005",
                    severity="HIGH",
                    line=line,
                    column=col,
                    message=f"Restricted high-risk module import '{mod_name}'",
                    snippet=_line_snippet(source_lines, node.start_point[0]),
                )
            )
        elif self.strict_imports and root_mod in _STRICT_ONLY_IMPORTS:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-005",
                    severity="HIGH",
                    line=line,
                    column=col,
                    message=f"Strict mode blocked module import '{mod_name}'",
                    snippet=_line_snippet(source_lines, node.start_point[0]),
                )
            )

    def _collect_var_aliases(
        self,
        node: Node,
        source_bytes: bytes,
        module_aliases: dict[str, str],
        symbol_aliases: dict[str, str],
        var_aliases: dict[str, str],
    ) -> None:
        # Two iterations catch chained aliases like a = eval; b = a
        assignments: list[tuple[str, str]] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur.type == "assignment":
                left = cur.child_by_field_name("left")
                right = cur.child_by_field_name("right")
                if left and right and left.type == "identifier" and right.type in ("identifier", "attribute"):
                    lhs = _node_text(left, source_bytes)
                    rhs = _node_text(right, source_bytes)
                    assignments.append((lhs, rhs))
            stack.extend(cur.children)

        for _ in range(3):
            for lhs, rhs in assignments:
                resolved = self._resolve_target(rhs, module_aliases, symbol_aliases, var_aliases)
                if resolved and lhs != resolved:
                    var_aliases[lhs] = resolved

    def _resolve_target(
        self,
        raw: str,
        module_aliases: dict[str, str],
        symbol_aliases: dict[str, str],
        var_aliases: dict[str, str],
    ) -> str:
        if raw in var_aliases:
            return var_aliases[raw]
        if raw in symbol_aliases:
            return symbol_aliases[raw]
        if "." in raw:
            head, tail = raw.split(".", 1)
            if head in module_aliases:
                return f"{module_aliases[head]}.{tail}"
            if head in symbol_aliases:
                return f"{symbol_aliases[head]}.{tail}"
        return raw

    def _walk(
        self,
        node: Node,
        source_bytes: bytes,
        source_lines: list[str],
        module_aliases: dict[str, str],
        symbol_aliases: dict[str, str],
        var_aliases: dict[str, str],
        findings: list[SecurityFinding],
    ) -> None:
        line = node.start_point[0] + 1
        col = node.start_point[1] + 1
        snippet = _line_snippet(source_lines, node.start_point[0])

        # AK-SEC-011: Syntax ERROR / MISSING nodes detected by Tree-sitter
        if self.block_syntax_errors and (node.type == "ERROR" or node.is_missing):
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-011",
                    severity="HIGH",
                    line=line,
                    column=col,
                    message=f"Tree-sitter syntax error node ({node.type})",
                    snippet=snippet,
                )
            )

        # AK-SEC-010: Prompt-injection instructions inside comments
        if node.type == "comment":
            comment_text = _node_text(node, source_bytes)
            if _PROMPT_INJECTION_RE.search(comment_text):
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-010",
                        severity="MEDIUM",
                        line=line,
                        column=col,
                        message="Suspicious prompt-injection / gate-bypass directive in comment",
                        snippet=snippet,
                    )
                )

        # AK-SEC-004: Dunder reflection attribute access
        if node.type == "attribute":
            attr = _node_text(node.child_by_field_name("attribute"), source_bytes)
            if attr in _REFLECTION_ATTRS:
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-004",
                        severity="HIGH",
                        line=line,
                        column=col,
                        message=f"Restricted reflection attribute access '{attr}'",
                        snippet=snippet,
                    )
                )

        # AK-SEC-007: Hardcoded credentials in assignments
        if node.type == "assignment":
            self._check_secret_assignment(node, source_bytes, source_lines, findings)
        elif node.type == "string":
            raw_str = _unquote(_node_text(node, source_bytes))
            for pattern in _SECRET_VALUE_RES:
                if pattern.search(raw_str):
                    findings.append(
                        SecurityFinding(
                            rule_id="AK-SEC-007",
                            severity="HIGH",
                            line=line,
                            column=col,
                            message="Hardcoded credential/private-key pattern detected in string literal",
                            snippet="[REDACTED_SECRET_LINE]",
                        )
                    )
                    break

        # Call rules (AK-SEC-001, 002, 003, 004, 006, 008, 009)
        if node.type == "call":
            self._check_call(
                node, source_bytes, source_lines, module_aliases, symbol_aliases, var_aliases, findings
            )

        for child in node.children:
            self._walk(
                child, source_bytes, source_lines, module_aliases, symbol_aliases, var_aliases, findings
            )

    def _check_secret_assignment(
        self,
        node: Node,
        source_bytes: bytes,
        source_lines: list[str],
        findings: list[SecurityFinding],
    ) -> None:
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or right is None:
            return
        if left.type != "identifier" or right.type != "string":
            return
        var_name = _node_text(left, source_bytes)
        if not _SECRET_VAR_RE.search(var_name):
            return
        # Skip interpolated f-strings or empty/placeholder values
        raw_text = _node_text(right, source_bytes)
        if any(c.type == "interpolation" for c in right.children):
            return
        val = _unquote(raw_text).strip()
        if len(val) < 8 or val.lower() in _PLACEHOLDER_VALUES or val.startswith(("$", "{", "<")):
            return
        findings.append(
            SecurityFinding(
                rule_id="AK-SEC-007",
                severity="HIGH",
                line=node.start_point[0] + 1,
                column=node.start_point[1] + 1,
                message=f"Potential hardcoded secret assigned to '{var_name}'",
                snippet=f"{var_name} = [REDACTED]",
            )
        )

    def _check_call(
        self,
        node: Node,
        source_bytes: bytes,
        source_lines: list[str],
        module_aliases: dict[str, str],
        symbol_aliases: dict[str, str],
        var_aliases: dict[str, str],
        findings: list[SecurityFinding],
    ) -> None:
        func_node = node.child_by_field_name("function")
        args_node = node.child_by_field_name("arguments")
        if func_node is None:
            return

        raw_call = _node_text(func_node, source_bytes)
        resolved = self._resolve_target(raw_call, module_aliases, symbol_aliases, var_aliases)
        is_aliased = (
            self.track_aliases
            and (raw_call != resolved)
            and (raw_call in var_aliases or raw_call in symbol_aliases)
        )
        line = node.start_point[0] + 1
        col = node.start_point[1] + 1
        snippet = _line_snippet(source_lines, node.start_point[0])

        # Also handle malformed calls where alias is checked even if disabled doesn't resolve
        target = resolved if self.track_aliases else raw_call
        if "." in raw_call and not self.track_aliases:
            head, tail = raw_call.split(".", 1)
            if head in module_aliases:
                target = f"{module_aliases[head]}.{tail}"

        # AK-SEC-001: Dangerous builtins
        if target in _DANGEROUS_BUILTINS:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-009" if is_aliased else "AK-SEC-001",
                    severity="CRITICAL",
                    line=line,
                    column=col,
                    message=(
                        f"Aliased restricted builtin call '{raw_call}()' -> '{target}()'"
                        if is_aliased
                        else f"Restricted builtin call '{target}()'"
                    ),
                    snippet=snippet,
                )
            )
            return

        # Split module/object prefix and method/attr name
        parts = target.split(".")
        root_name = parts[0]
        attr_name = parts[-1]

        # AK-SEC-002: Unsafe OS / process execution
        if (
            (root_name == "os" and attr_name in _DANGEROUS_OS_FUNCS)
            or (root_name == "commands")
            or (attr_name in {"system", "popen"} and root_name in {"os", "posix", "nt"})
        ):
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-009" if is_aliased else "AK-SEC-002",
                    severity="CRITICAL",
                    line=line,
                    column=col,
                    message=f"Unsafe OS process execution '{target}()'",
                    snippet=snippet,
                )
            )
            return

        if root_name == "subprocess" and attr_name in _SUBPROCESS_FUNCS:
            if self._has_kwarg_value(args_node, source_bytes, "shell", "True"):
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-009" if is_aliased else "AK-SEC-002",
                        severity="CRITICAL",
                        line=line,
                        column=col,
                        message=f"Unsafe subprocess call '{target}(..., shell=True)'",
                        snippet=snippet,
                    )
                )
                return

        # Fallback: direct method names known to be OS exec when module import is absent (partial snippet)
        if func_node.type == "attribute" and attr_name in {"system", "popen"}:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-002",
                    severity="CRITICAL",
                    line=line,
                    column=col,
                    message=f"Unsafe OS process execution '{raw_call}()'",
                    snippet=snippet,
                )
            )
            return

        # AK-SEC-003: Unsafe deserialization
        if root_name in _UNSAFE_DESER_CALLS and attr_name in _UNSAFE_DESER_CALLS[root_name]:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-009" if is_aliased else "AK-SEC-003",
                    severity="CRITICAL",
                    line=line,
                    column=col,
                    message=f"Unsafe deserialization call '{target}()'",
                    snippet=snippet,
                )
            )
            return

        if root_name == "yaml" and attr_name == "load":
            loader_val = self._get_kwarg_value(args_node, source_bytes, "Loader")
            if loader_val is None or loader_val.split(".")[-1] not in _SAFE_YAML_LOADERS:
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-009" if is_aliased else "AK-SEC-003",
                        severity="CRITICAL",
                        line=line,
                        column=col,
                        message="Unsafe yaml.load() without SafeLoader; use yaml.safe_load()",
                        snippet=snippet,
                    )
                )
                return

        # AK-SEC-004: importlib / reflection escape
        if target in {"importlib.import_module", "importlib.__import__"}:
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-004",
                    severity="HIGH",
                    line=line,
                    column=col,
                    message=f"Dynamic module import '{target}()'",
                    snippet=snippet,
                )
            )
            return

        if target == "getattr" and args_node is not None:
            pos_args = [c for c in args_node.named_children if c.type != "keyword_argument"]
            if pos_args:
                first = _node_text(pos_args[0], source_bytes)
                second = _unquote(_node_text(pos_args[1], source_bytes)) if len(pos_args) > 1 else ""
                if first in {"__builtins__", "builtins"} or second in _DANGEROUS_BUILTINS | _REFLECTION_ATTRS:
                    findings.append(
                        SecurityFinding(
                            rule_id="AK-SEC-004",
                            severity="HIGH",
                            line=line,
                            column=col,
                            message=f"Dynamic reflection access via getattr({first}, '{second}')",
                            snippet=snippet,
                        )
                    )
                    return

        # AK-SEC-006: SQL injection via interpolated/concatenated query strings
        if attr_name in _SQL_METHODS and args_node is not None:
            pos_args = [c for c in args_node.named_children if c.type != "keyword_argument"]
            if pos_args and self._is_dynamic_sql_expr(pos_args[0], source_bytes):
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-006",
                        severity="HIGH",
                        line=line,
                        column=col,
                        message=f"Potential SQL injection: dynamically formatted query passed to '{attr_name}()'",
                        snippet=snippet,
                    )
                )

        # AK-SEC-008: Weak crypto / disabled TLS verification
        if root_name == "hashlib" and attr_name in _WEAK_HASHES:
            if not self._has_kwarg_value(args_node, source_bytes, "usedforsecurity", "False"):
                findings.append(
                    SecurityFinding(
                        rule_id="AK-SEC-008",
                        severity="MEDIUM",
                        line=line,
                        column=col,
                        message=f"Weak hash algorithm '{target}()' (prefer SHA-256+)",
                        snippet=snippet,
                    )
                )
        if root_name in _HTTP_MODULES and self._has_kwarg_value(args_node, source_bytes, "verify", "False"):
            findings.append(
                SecurityFinding(
                    rule_id="AK-SEC-008",
                    severity="MEDIUM",
                    line=line,
                    column=col,
                    message=f"TLS certificate verification disabled in '{target}(..., verify=False)'",
                    snippet=snippet,
                )
            )

    def _get_kwarg_value(self, args_node: Node | None, source_bytes: bytes, key: str) -> str | None:
        if args_node is None:
            return None
        for child in args_node.named_children:
            if child.type == "keyword_argument":
                name_n = child.child_by_field_name("name")
                val_n = child.child_by_field_name("value")
                if _node_text(name_n, source_bytes) == key:
                    return _node_text(val_n, source_bytes)
        return None

    def _has_kwarg_value(self, args_node: Node | None, source_bytes: bytes, key: str, expected: str) -> bool:
        val = self._get_kwarg_value(args_node, source_bytes, key)
        return val == expected

    def _is_dynamic_sql_expr(self, arg: Node, source_bytes: bytes) -> bool:
        sql_kw = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|WHERE)\b", re.IGNORECASE)
        text = _node_text(arg, source_bytes)
        if not sql_kw.search(text):
            return False
        if arg.type == "string":
            return any(c.type == "interpolation" for c in arg.children)
        if arg.type == "binary_operator":
            return any(c.type in ("+", "%") for c in arg.children)
        if arg.type == "call":
            func_n = arg.child_by_field_name("function")
            if func_n and _node_text(func_n, source_bytes).endswith(".format"):
                return True
        return False


def verify_compilation_sandbox(prefix: str, infill: str, suffix: str) -> tuple[bool, str]:
    """Validate reconstructed Python code builds a compilable AST without executing it."""
    reconstructed = f"{prefix}\n{infill}\n{suffix}"
    try:
        tree = ast.parse(reconstructed, filename="<aether_sandbox>")
        compile(tree, filename="<aether_sandbox>", mode="exec")
        return True, "AST Validation Successful"
    except SyntaxError as err:
        return False, f"AST Syntax Violation: {err}"
    except ValueError as err:
        return False, f"AST Compilation Violation: {err}"
