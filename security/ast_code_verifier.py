"""
Project Ultron v4.0 - Python AST Code Verifier
Statically parses and validates synthesized dynamic Python scripts before sandbox execution.
"""

import ast
import logging
from typing import List, Tuple, Set

logger = logging.getLogger("Ultron.ASTVerifier")


class ASTCodeVerifier(ast.NodeVisitor):
    """Inspects AST nodes of generated code to detect unsafe calls, imports, or attributes."""

    FORBIDDEN_IMPORTS: Set[str] = {
        "ctypes",
        "winreg",
        "msvcrt",
        "pty",
        "posix",
        "_thread",
    }

    FORBIDDEN_CALLS: Set[str] = {
        "eval",
        "exec",
        "__import__",
        "compile",
        "globals",
        "locals",
    }

    FORBIDDEN_ATTRIBUTES: Set[str] = {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__code__",
        "__builtins__",
    }

    def __init__(self) -> None:
        self.violations: List[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            base_module = alias.name.split(".")[0]
            if base_module in self.FORBIDDEN_IMPORTS:
                self.violations.append(
                    f"Line {node.lineno}: Prohibited module import '{alias.name}'"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            base_module = node.module.split(".")[0]
            if base_module in self.FORBIDDEN_IMPORTS:
                self.violations.append(
                    f"Line {node.lineno}: Prohibited module import from '{node.module}'"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check direct calls e.g. eval(...)
        if isinstance(node.func, ast.Name):
            if node.func.id in self.FORBIDDEN_CALLS:
                self.violations.append(
                    f"Line {node.lineno}: Forbidden dangerous function call '{node.func.id}()'"
                )

        # Check attribute calls e.g. os.system(...)
        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            if attr_name in ("system", "popen", "spawnl", "execv"):
                self.violations.append(
                    f"Line {node.lineno}: Dangerous OS execution invocation '.{attr_name}()'"
                )

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in self.FORBIDDEN_ATTRIBUTES:
            self.violations.append(
                f"Line {node.lineno}: Forbidden introspection/sandbox-escape attribute access '.{node.attr}'"
            )
        self.generic_visit(node)


def verify_python_code(code_str: str) -> Tuple[bool, List[str]]:
    """
    Statically analyzes Python code string using the AST verifier.
    Returns (is_valid, list_of_violations).
    """
    try:
        parsed_ast = ast.parse(code_str)
    except SyntaxError as syn_err:
        return False, [f"SyntaxError in synthesized script: {syn_err}"]

    verifier = ASTCodeVerifier()
    verifier.visit(parsed_ast)

    if verifier.violations:
        for v in verifier.violations:
            logger.warning("AST Verification Failure: %s", v)
        return False, verifier.violations

    return True, []
