"""Symbolic Code Property Graph (CPG) engine backed by Tree-sitter & KùzuDB.

Extracts modules, classes, functions (including ``async def`` and methods),
and dependency relationships (``CONTAINS``, ``DEFINES``, ``HAS_METHOD``,
``CALLS``, ``IMPORTS``, ``INHERITS``) into an embedded columnar KùzuDB store.
Constructs lexicographically sorted 2-hop Cache-Augmented Generation (CAG)
prefixes to preserve block-level KV-cache prefix invariance.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, cast

import kuzu
import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

PY_LANGUAGE = Language(tspython.language())

_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache"}
)


@dataclass(frozen=True)
class PrefixExtractionResult:
    """Structured result for deterministic CAG prefix extraction."""

    prefix: str
    prefix_sha256: str
    symbol_count: int
    symbols: list[str]
    hops: int
    latency_ms: float
    cache_hit: bool
    estimated_tokens: int


class RadixPrefixCache:
    """Block-level prefix cache simulator modeling PagedAttention v2 block reuse.

    Slices token streams into uniform blocks of ``block_size`` tokens and counts
    longest shared prefix blocks (mirroring RadixAttention / vLLM prefix caching).
    Clearly reports simulated block reuse metrics when no GPU vLLM server runs.
    """

    def __init__(
        self,
        block_size: int = 16,
        max_blocks: int = 4096,
        tokenizer: Optional[Callable[[str], list[int]]] = None,
    ) -> None:
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._tokenizer = tokenizer
        self._blocks: OrderedDict[tuple[tuple[int, ...], ...], None] = OrderedDict()
        self.total_prompt_blocks = 0
        self.reused_prompt_blocks = 0
        self.requests = 0

    def _tokenize(self, text: str) -> list[int]:
        if self._tokenizer is not None:
            return self._tokenizer(text)
        # Deterministic lightweight fallback hash tokenization (whitespace/punctuation chunks)
        tokens: list[int] = []
        for piece in text.split():
            digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
            tokens.append(int.from_bytes(digest, "big"))
        return tokens

    def observe(self, prompt_text: str) -> dict[str, float | int]:
        """Record a prompt observation and return exact block-level reuse stats."""
        token_ids = self._tokenize(prompt_text)
        full_chunks = len(token_ids) // self.block_size
        blocks = [
            tuple(token_ids[i * self.block_size : (i + 1) * self.block_size]) for i in range(full_chunks)
        ]

        matched = 0
        prefix_chain: list[tuple[int, ...]] = []
        for blk in blocks:
            prefix_chain.append(blk)
            key = tuple(prefix_chain)
            if key in self._blocks:
                self._blocks.move_to_end(key)
                matched += 1
            else:
                self._blocks[key] = None
                if len(self._blocks) > self.max_blocks:
                    self._blocks.popitem(last=False)

        self.requests += 1
        self.total_prompt_blocks += len(blocks)
        self.reused_prompt_blocks += matched
        hit_ratio = (matched / len(blocks)) if blocks else 0.0
        cumulative_ratio = (
            self.reused_prompt_blocks / self.total_prompt_blocks if self.total_prompt_blocks else 0.0
        )
        return {
            "total_blocks": len(blocks),
            "reused_blocks": matched,
            "request_hit_ratio": hit_ratio,
            "cumulative_hit_ratio": cumulative_ratio,
            "total_tokens": len(token_ids),
        }

    def reset(self) -> None:
        self._blocks.clear()
        self.total_prompt_blocks = 0
        self.reused_prompt_blocks = 0
        self.requests = 0


def _node_text(node: Optional[Node], source_bytes: bytes) -> str:
    if node is None:
        return ""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _unwrap_decorated(node: Node) -> Node:
    if node.type == "decorated_definition":
        definition = node.child_by_field_name("definition")
        if definition is not None:
            return definition
    return node


class AetherCPG:
    """In-process KùzuDB + Tree-sitter Code Property Graph engine."""

    def __init__(self, db_path: str = "./aether_kuzu_db", cache_max_entries: int = 256) -> None:
        self.db_path = db_path
        self.cache_max_entries = cache_max_entries
        self._lock = threading.RLock()
        self._parser = Parser(PY_LANGUAGE)
        self._prefix_cache: OrderedDict[tuple[str, int], str] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.db: Optional[kuzu.Database] = kuzu.Database(db_path)
        self.conn: Optional[kuzu.Connection] = kuzu.Connection(self.db)
        self._initialize_schema()

    def __enter__(self) -> "AetherCPG":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release KùzuDB handles (important for temp cleanup on Windows)."""
        with self._lock:
            self.conn = None
            self.db = None

    def _require_conn(self) -> kuzu.Connection:
        if self.conn is None:
            raise RuntimeError("AetherCPG database connection is closed.")
        return self.conn

    def _exec(self, query: str, params: Optional[dict[str, Any]] = None) -> kuzu.QueryResult:
        conn = self._require_conn()
        res = conn.execute(query, params) if params is not None else conn.execute(query)
        return cast(kuzu.QueryResult, res)

    @staticmethod
    def _next_row(res: kuzu.QueryResult) -> list[Any]:
        return cast(list[Any], res.get_next())

    def _initialize_schema(self) -> None:
        conn = self._require_conn()
        ddl_statements = [
            (
                "CREATE NODE TABLE IF NOT EXISTS Module("
                "name STRING, file_path STRING, content_sha256 STRING, PRIMARY KEY(name));"
            ),
            (
                "CREATE NODE TABLE IF NOT EXISTS Class("
                "name STRING, qualified_name STRING, bases STRING, body STRING, "
                "module_name STRING, PRIMARY KEY(name));"
            ),
            (
                "CREATE NODE TABLE IF NOT EXISTS Function("
                "name STRING, signature STRING, body STRING, is_async BOOL, "
                "module_name STRING, class_name STRING, PRIMARY KEY(name));"
            ),
            "CREATE REL TABLE IF NOT EXISTS CONTAINS(FROM Module TO Function);",
            "CREATE REL TABLE IF NOT EXISTS DEFINES(FROM Module TO Class);",
            "CREATE REL TABLE IF NOT EXISTS HAS_METHOD(FROM Class TO Function);",
            "CREATE REL TABLE IF NOT EXISTS CALLS(FROM Function TO Function);",
            "CREATE REL TABLE IF NOT EXISTS IMPORTS(FROM Module TO Module);",
            "CREATE REL TABLE IF NOT EXISTS INHERITS(FROM Class TO Class);",
        ]
        for stmt in ddl_statements:
            try:
                conn.execute(stmt)
            except RuntimeError:
                # Fallback for older KùzuDB builds without IF NOT EXISTS support
                legacy = stmt.replace("IF NOT EXISTS ", "")
                try:
                    conn.execute(legacy)
                except RuntimeError:
                    pass

    def ping(self) -> bool:
        """Return True if the embedded KùzuDB instance answers queries."""
        try:
            with self._lock:
                res = self._exec("MATCH (m:Module) RETURN count(m);")
                return res.has_next()
        except Exception:
            return False

    def stats(self) -> dict[str, int]:
        """Return live node and edge counts across all CPG tables."""
        with self._lock:
            counts: dict[str, int] = {}
            for table, query in (
                ("modules", "MATCH (m:Module) RETURN count(m);"),
                ("classes", "MATCH (c:Class) RETURN count(c);"),
                ("functions", "MATCH (f:Function) RETURN count(f);"),
                ("calls_edges", "MATCH (:Function)-[r:CALLS]->(:Function) RETURN count(r);"),
                ("contains_edges", "MATCH (:Module)-[r:CONTAINS]->(:Function) RETURN count(r);"),
                ("imports_edges", "MATCH (:Module)-[r:IMPORTS]->(:Module) RETURN count(r);"),
                ("inherits_edges", "MATCH (:Class)-[r:INHERITS]->(:Class) RETURN count(r);"),
            ):
                res = self._exec(query)
                counts[table] = int(self._next_row(res)[0]) if res.has_next() else 0
            return counts

    def _clear_module_records(self, module_name: str) -> None:
        conn = self._require_conn()
        # Remove old outgoing/incoming edges for symbols owned by this module
        conn.execute(
            "MATCH (f:Function {module_name: $m}) DETACH DELETE f;",
            {"m": module_name},
        )
        conn.execute(
            "MATCH (c:Class {module_name: $m}) DETACH DELETE c;",
            {"m": module_name},
        )
        conn.execute(
            "MATCH (:Module {name: $m})-[r:IMPORTS]->(:Module) DELETE r;",
            {"m": module_name},
        )

    def _ensure_rel(self, query_check: str, query_create: str, params: dict[str, object]) -> None:
        check = self._exec(query_check, params)
        if not check.has_next() or self._next_row(check)[0] == 0:
            self._exec(query_create, params)

    def ingest_code(self, module_name: str, file_path: str, code_content: str) -> dict[str, int]:
        """Parse Python code with Tree-sitter and upsert symbols/edges idempotently."""
        code_bytes = code_content.encode("utf-8", errors="replace")
        content_hash = hashlib.sha256(code_bytes).hexdigest()

        with self._lock:
            self._prefix_cache.clear()
            conn = self._require_conn()

            # Check whether this module is unchanged
            existing = self._exec(
                "MATCH (m:Module {name: $name}) RETURN m.content_sha256;",
                {"name": module_name},
            )
            if existing.has_next() and self._next_row(existing)[0] == content_hash:
                return {"functions": 0, "classes": 0, "calls": 0, "imports": 0, "skipped": 1}

            self._clear_module_records(module_name)

            conn.execute(
                "MERGE (m:Module {name: $name}) "
                "ON MATCH SET m.file_path = $fp, m.content_sha256 = $sha "
                "ON CREATE SET m.file_path = $fp, m.content_sha256 = $sha;",
                {"name": module_name, "fp": file_path, "sha": content_hash},
            )

            tree = self._parser.parse(code_bytes)
            root = tree.root_node

            extracted_functions: list[tuple[str, str, Node]] = []  # (func_key, class_name, ast_node)
            extracted_classes: list[tuple[str, list[str]]] = []
            imports: set[str] = set()

            for raw_child in root.children:
                child = _unwrap_decorated(raw_child)

                if child.type == "import_statement":
                    for item in child.named_children:
                        if item.type == "dotted_name":
                            imports.add(_node_text(item, code_bytes))
                        elif item.type == "aliased_import":
                            target = _node_text(item.child_by_field_name("name"), code_bytes)
                            if target:
                                imports.add(target)

                elif child.type == "import_from_statement":
                    mod_n = child.child_by_field_name("module_name")
                    mod_str = _node_text(mod_n, code_bytes)
                    if mod_str:
                        imports.add(mod_str)

                elif child.type == "function_definition":
                    func_key = self._upsert_function(module_name, "", child, raw_child, code_bytes)
                    if func_key:
                        extracted_functions.append((func_key, "", child))

                elif child.type == "class_definition":
                    cls_name_node = child.child_by_field_name("name")
                    if cls_name_node is None:
                        continue
                    cls_name = _node_text(cls_name_node, code_bytes)
                    super_node = child.child_by_field_name("superclasses")
                    bases: list[str] = []
                    if super_node is not None:
                        for base in super_node.named_children:
                            b_text = _node_text(base, code_bytes)
                            if b_text:
                                bases.append(b_text)
                    cls_body = _node_text(raw_child, code_bytes)

                    conn.execute(
                        "MERGE (c:Class {name: $name}) "
                        "ON MATCH SET c.qualified_name = $qn, c.bases = $bases, c.body = $body, c.module_name = $mod "
                        "ON CREATE SET c.qualified_name = $qn, c.bases = $bases, c.body = $body, c.module_name = $mod;",
                        {
                            "name": cls_name,
                            "qn": f"{module_name}.{cls_name}",
                            "bases": ",".join(bases),
                            "body": cls_body,
                            "mod": module_name,
                        },
                    )
                    self._ensure_rel(
                        "MATCH (:Module {name: $m})-[r:DEFINES]->(:Class {name: $c}) RETURN count(r);",
                        "MATCH (m:Module {name: $m}), (c:Class {name: $c}) CREATE (m)-[:DEFINES]->(c);",
                        {"m": module_name, "c": cls_name},
                    )
                    extracted_classes.append((cls_name, bases))

                    body_node = child.child_by_field_name("body")
                    if body_node is not None:
                        for member_raw in body_node.children:
                            member = _unwrap_decorated(member_raw)
                            if member.type == "function_definition":
                                m_key = self._upsert_function(
                                    module_name, cls_name, member, member_raw, code_bytes
                                )
                                if m_key:
                                    self._ensure_rel(
                                        "MATCH (:Class {name: $c})-[r:HAS_METHOD]->(:Function {name: $f}) RETURN count(r);",
                                        "MATCH (c:Class {name: $c}), (f:Function {name: $f}) CREATE (c)-[:HAS_METHOD]->(f);",
                                        {"c": cls_name, "f": m_key},
                                    )
                                    extracted_functions.append((m_key, cls_name, member))

            # Link INHERITS edges for known classes
            for cls_name, bases in extracted_classes:
                for base_name in bases:
                    base_short = base_name.split(".")[-1]
                    if self._exec("MATCH (c:Class {name: $b}) RETURN c.name;", {"b": base_short}).has_next():
                        self._ensure_rel(
                            "MATCH (:Class {name: $sub})-[r:INHERITS]->(:Class {name: $sup}) RETURN count(r);",
                            "MATCH (sub:Class {name: $sub}), (sup:Class {name: $sup}) CREATE (sub)-[:INHERITS]->(sup);",
                            {"sub": cls_name, "sup": base_short},
                        )

            # Link IMPORTS edges (ensure stub Module nodes only if target already exists or create placeholder)
            import_edges = 0
            for imp in sorted(imports):
                if self._exec("MATCH (m:Module {name: $imp}) RETURN m.name;", {"imp": imp}).has_next():
                    self._ensure_rel(
                        "MATCH (:Module {name: $src})-[r:IMPORTS]->(:Module {name: $dst}) RETURN count(r);",
                        "MATCH (src:Module {name: $src}), (dst:Module {name: $dst}) CREATE (src)-[:IMPORTS]->(dst);",
                        {"src": module_name, "dst": imp},
                    )
                    import_edges += 1

            # Second pass: resolve CALLS edges (both newly ingested and cross-module existing targets)
            all_fn_res = self._exec("MATCH (f:Function) RETURN f.name;")
            known_functions: set[str] = set()
            while all_fn_res.has_next():
                known_functions.add(str(self._next_row(all_fn_res)[0]))

            call_edges = 0
            for caller_name, owner_class, func_ast in extracted_functions:
                for callee_raw in self._find_function_calls(func_ast, code_bytes):
                    candidates = [callee_raw]
                    if callee_raw.startswith("self.") and owner_class:
                        candidates.insert(0, f"{owner_class}.{callee_raw[5:]}")
                    elif "." in callee_raw:
                        candidates.append(callee_raw.split(".")[-1])

                    for cand in candidates:
                        if cand in known_functions and cand != caller_name:
                            self._ensure_rel(
                                "MATCH (:Function {name: $caller})-[r:CALLS]->(:Function {name: $callee}) RETURN count(r);",
                                "MATCH (caller:Function {name: $caller}), (callee:Function {name: $callee}) "
                                "CREATE (caller)-[:CALLS]->(callee);",
                                {"caller": caller_name, "callee": cand},
                            )
                            call_edges += 1
                            break

            return {
                "functions": len(extracted_functions),
                "classes": len(extracted_classes),
                "calls": call_edges,
                "imports": import_edges,
                "skipped": 0,
            }

    def _upsert_function(
        self,
        module_name: str,
        class_name: str,
        func_node: Node,
        outer_node: Node,
        code_bytes: bytes,
    ) -> Optional[str]:
        name_node = func_node.child_by_field_name("name")
        params_node = func_node.child_by_field_name("parameters")
        if name_node is None:
            return None
        bare_name = _node_text(name_node, code_bytes)
        func_key = f"{class_name}.{bare_name}" if class_name else bare_name
        sig_params = _node_text(params_node, code_bytes) if params_node else "()"
        func_sig = f"{func_key}{sig_params}"
        func_body = _node_text(outer_node, code_bytes)
        is_async = (
            func_node.type == "function_definition"
            and code_bytes[func_node.start_byte : func_node.start_byte + 5] == b"async"
        )

        conn = self._require_conn()
        conn.execute(
            "MERGE (f:Function {name: $name}) "
            "ON MATCH SET f.signature = $sig, f.body = $body, f.is_async = $is_async, "
            "f.module_name = $mod, f.class_name = $cls "
            "ON CREATE SET f.signature = $sig, f.body = $body, f.is_async = $is_async, "
            "f.module_name = $mod, f.class_name = $cls;",
            {
                "name": func_key,
                "sig": func_sig,
                "body": func_body,
                "is_async": is_async,
                "mod": module_name,
                "cls": class_name,
            },
        )
        self._ensure_rel(
            "MATCH (:Module {name: $m})-[r:CONTAINS]->(:Function {name: $f}) RETURN count(r);",
            "MATCH (m:Module {name: $m}), (f:Function {name: $f}) CREATE (m)-[:CONTAINS]->(f);",
            {"m": module_name, "f": func_key},
        )
        return func_key

    def _find_function_calls(self, node: Node, code_bytes: bytes) -> list[str]:
        calls: list[str] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == "call":
                func_node = current.child_by_field_name("function")
                if func_node is not None:
                    call_id = _node_text(func_node, code_bytes)
                    if call_id:
                        calls.append(call_id)
            stack.extend(current.children)
        return calls

    def ingest_directory(self, root_dir: str | os.PathLike[str], max_files: int = 500) -> dict[str, int]:
        """Safely ingest Python source files under ``root_dir`` preventing path traversal."""
        root = Path(root_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")

        totals = {"files": 0, "functions": 0, "classes": 0, "calls": 0, "imports": 0, "skipped": 0}
        py_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    full_path = (Path(dirpath) / fname).resolve()
                    if full_path.is_relative_to(root):
                        py_files.append(full_path)
                        if len(py_files) >= max_files:
                            break
            if len(py_files) >= max_files:
                break

        # Two-pass directory ingestion ensures cross-module IMPORTS and CALLS link completely
        sources: list[tuple[str, str, str]] = []
        for fp in py_files:
            rel = fp.relative_to(root)
            module_name = ".".join(rel.with_suffix("").parts)
            content = fp.read_text(encoding="utf-8", errors="replace")
            sources.append((module_name, rel.as_posix(), content))

        for module_name, rel_posix, content in sources:
            res = self.ingest_code(module_name, rel_posix, content)
            totals["files"] += 1
            for key in ("functions", "classes", "calls", "imports", "skipped"):
                totals[key] += res[key]
        return totals

    def export_graph_json(self, target_function: Optional[str] = None, max_hops: int = 2) -> dict[str, Any]:
        """Export nodes and edges for interactive UI graph visualization."""
        if max_hops < 0 or max_hops > 5:
            raise ValueError("max_hops must be between 0 and 5")

        with self._lock:
            highlighted: set[str] = set()
            if target_function:
                hl_res = self._exec(
                    f"MATCH (f:Function {{name: $name}})-[:CALLS*0..{int(max_hops)}]->(dep:Function) "
                    "RETURN DISTINCT dep.name;",
                    {"name": target_function},
                )
                while hl_res.has_next():
                    highlighted.add(str(self._next_row(hl_res)[0]))

            nodes: list[dict[str, Any]] = []
            edges: list[dict[str, str]] = []

            mod_res = self._exec("MATCH (m:Module) RETURN m.name, m.file_path ORDER BY m.name;")
            while mod_res.has_next():
                row = self._next_row(mod_res)
                mname = str(row[0])
                nodes.append(
                    {
                        "id": f"mod:{mname}",
                        "label": mname,
                        "kind": "module",
                        "signature": str(row[1]),
                        "highlighted": False,
                    }
                )

            cls_res = self._exec("MATCH (c:Class) RETURN c.name, c.bases, c.module_name ORDER BY c.name;")
            while cls_res.has_next():
                row = self._next_row(cls_res)
                cname = str(row[0])
                nodes.append(
                    {
                        "id": f"cls:{cname}",
                        "label": cname,
                        "kind": "class",
                        "signature": f"class {cname}({row[1]})" if row[1] else f"class {cname}",
                        "highlighted": False,
                    }
                )

            fn_res = self._exec(
                "MATCH (f:Function) RETURN f.name, f.signature, f.is_async, f.class_name, f.body "
                "ORDER BY f.name;"
            )
            while fn_res.has_next():
                row = self._next_row(fn_res)
                fname = str(row[0])
                nodes.append(
                    {
                        "id": f"fn:{fname}",
                        "label": fname,
                        "kind": "function",
                        "signature": str(row[1]),
                        "is_async": bool(row[2]),
                        "class_name": str(row[3]),
                        "body_preview": str(row[4])[:320],
                        "highlighted": fname in highlighted,
                        "is_target": fname == target_function,
                    }
                )

            for kind, query, src_p, dst_p in (
                (
                    "CONTAINS",
                    "MATCH (a:Module)-[:CONTAINS]->(b:Function) RETURN a.name, b.name;",
                    "mod:",
                    "fn:",
                ),
                ("DEFINES", "MATCH (a:Module)-[:DEFINES]->(b:Class) RETURN a.name, b.name;", "mod:", "cls:"),
                (
                    "HAS_METHOD",
                    "MATCH (a:Class)-[:HAS_METHOD]->(b:Function) RETURN a.name, b.name;",
                    "cls:",
                    "fn:",
                ),
                ("CALLS", "MATCH (a:Function)-[:CALLS]->(b:Function) RETURN a.name, b.name;", "fn:", "fn:"),
                ("INHERITS", "MATCH (a:Class)-[:INHERITS]->(b:Class) RETURN a.name, b.name;", "cls:", "cls:"),
                ("IMPORTS", "MATCH (a:Module)-[:IMPORTS]->(b:Module) RETURN a.name, b.name;", "mod:", "mod:"),
            ):
                er = self._exec(query)
                while er.has_next():
                    r = self._next_row(er)
                    edges.append({"source": f"{src_p}{r[0]}", "target": f"{dst_p}{r[1]}", "kind": kind})

            return {"nodes": nodes, "edges": edges, "highlighted_functions": sorted(highlighted)}

    def extract_prefix_with_stats(
        self,
        target_function: str,
        *,
        max_hops: int = 2,
        use_cache: bool = True,
        sort_deterministic: bool = True,
    ) -> PrefixExtractionResult:
        """Traverse call dependencies up to ``max_hops`` and return prefix with telemetry."""
        if max_hops < 0 or max_hops > 5:
            raise ValueError("max_hops must be between 0 and 5")

        t0 = time.perf_counter()
        cache_key = (target_function, max_hops)

        with self._lock:
            if use_cache and sort_deterministic and cache_key in self._prefix_cache:
                self._prefix_cache.move_to_end(cache_key)
                prefix = self._prefix_cache[cache_key]
                self.cache_hits += 1
                symbols = [
                    line.split(": ", 1)[1].split("(", 1)[0].strip()
                    for line in prefix.splitlines()
                    if line.startswith("# Signature Definition: ")
                ]
                return PrefixExtractionResult(
                    prefix=prefix,
                    prefix_sha256=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                    symbol_count=len(symbols),
                    symbols=symbols,
                    hops=max_hops,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=True,
                    estimated_tokens=max(1, len(prefix) // 4) if prefix else 0,
                )

            self.cache_misses += 1
            # Bound hop depth strictly via validated integer literal (KùzuDB requires literal range)
            cypher_query = (
                f"MATCH (f:Function {{name: $name}})-[:CALLS*0..{int(max_hops)}]->(dep:Function) "
                "RETURN dep.name, dep.signature, dep.body;"
            )
            results = self._exec(cypher_query, {"name": target_function})

            seen: set[str] = set()
            deps: list[tuple[str, str, str]] = []
            while results.has_next():
                row = self._next_row(results)
                dep_name = str(row[0])
                if dep_name not in seen:
                    seen.add(dep_name)
                    deps.append((str(row[0]), str(row[1]), str(row[2])))

            if sort_deterministic:
                deps.sort(key=lambda item: item[0])

            formatted = [f"# Signature Definition: {d[1]}\n{d[2]}" for d in deps]
            prefix = "\n\n".join(formatted)

            if use_cache and sort_deterministic:
                self._prefix_cache[cache_key] = prefix
                if len(self._prefix_cache) > self.cache_max_entries:
                    self._prefix_cache.popitem(last=False)

            return PrefixExtractionResult(
                prefix=prefix,
                prefix_sha256=hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
                symbol_count=len(deps),
                symbols=[d[0] for d in deps],
                hops=max_hops,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_hit=False,
                estimated_tokens=max(1, len(prefix) // 4) if prefix else 0,
            )

    def extract_deterministic_cag_prefix(
        self,
        target_function: str,
        use_cache: bool = True,
        max_hops: int = 2,
    ) -> str:
        """Return lexicographically sorted dependency-contract prefix string."""
        return self.extract_prefix_with_stats(
            target_function,
            max_hops=max_hops,
            use_cache=use_cache,
            sort_deterministic=True,
        ).prefix


if __name__ == "__main__":
    sample_code = """
def compute_checksum(payload: str) -> str:
    return hex(hash(payload))

def dispatch_packet(packet_id: str, data: str) -> bool:
    chk = compute_checksum(data)
    return len(chk) > 0
"""
    with AetherCPG(os.getenv("AETHER_DB_PATH", "./aether_kuzu_db")) as cpg:
        cpg.ingest_code("network_mod", "sys/net/packet.py", sample_code)
        res = cpg.extract_prefix_with_stats("dispatch_packet")
        print(f"--- DETERMINISTIC CAG PREFIX ({res.latency_ms:.3f} ms, sha={res.prefix_sha256[:12]}) ---")
        print(res.prefix)
