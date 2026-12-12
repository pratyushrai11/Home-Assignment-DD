"""MCP server `erp_db`: purchase orders and goods-receipt notes (stdio)."""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from servers.common import connect, norm_id, rows

server = MCPServer("erp_db", instructions="ERP purchase orders (pos, po_lines) and goods receipts (grns, grn_lines).")


def _need(x: str | None, what: str) -> str:
    v = norm_id(x)
    if not v:
        raise ToolError(f"{what} is required")
    return v


@server.tool()
def po_get(po_id: str) -> dict:
    """Get a purchase order: header (po_id, vendor_id) and its lines (line_no, item, qty,
    unit_price_inr). found=false if the PO does not exist."""
    pid = _need(po_id, "po_id")
    with connect() as con:
        r = rows(con, "SELECT po_id, vendor_id FROM pos WHERE UPPER(po_id)=?", (pid,))
        lines = rows(con, "SELECT line_no, item, qty, unit_price_inr FROM po_lines WHERE UPPER(po_id)=? ORDER BY line_no", (pid,)) if r else []
    return {"found": bool(r), "po": r[0] if r else None, "lines": lines, "searched": pid}


@server.tool()
def po_lines(po_id: str) -> dict:
    """Get the ordered lines of a purchase order: line_no, item, qty, unit_price_inr."""
    pid = _need(po_id, "po_id")
    with connect() as con:
        r = rows(con, "SELECT po_id, line_no, item, qty, unit_price_inr FROM po_lines WHERE UPPER(po_id)=? ORDER BY line_no", (pid,))
    return {"po_id": pid, "count": len(r), "lines": r}


@server.tool()
def grn_by_po(po_id: str) -> dict:
    """List the goods-receipt notes (GRNs) recorded against a purchase order, each with its received
    lines (line_no = PO line number, qty_received). count=0 means no GRN."""
    pid = _need(po_id, "po_id")
    with connect() as con:
        r = rows(con, "SELECT grn_id, po_id FROM grns WHERE UPPER(po_id)=? ORDER BY grn_id", (pid,))
        for g in r:
            g["lines"] = rows(con, "SELECT line_no, qty_received FROM grn_lines WHERE grn_id=? ORDER BY line_no", (g["grn_id"],))
    return {"po_id": pid, "count": len(r), "grns": r}


@server.tool()
def grn_lines(grn_ids: list[str] | None = None, po_id: str | None = None) -> dict:
    """Get received quantities. Pass grn_ids (one or more GRN ids), or po_id to get the lines of
    every GRN recorded against that PO. Each line has grn_id, line_no (the PO line number) and
    qty_received."""
    if isinstance(grn_ids, str):
        grn_ids = [grn_ids]
    ids = [norm_id(g) for g in grn_ids or [] if norm_id(g)]
    with connect() as con:
        if not ids and po_id:
            ids = [r["grn_id"] for r in rows(con, "SELECT grn_id FROM grns WHERE UPPER(po_id)=? ORDER BY grn_id", (norm_id(po_id),))]
            if not ids:
                return {"grn_ids": [], "po_id": norm_id(po_id), "count": 0, "lines": []}
        if not ids:
            raise ToolError("give grn_ids or po_id")
        q = ",".join("?" * len(ids))
        r = rows(con, f"SELECT grn_id, line_no, qty_received FROM grn_lines WHERE UPPER(grn_id) IN ({q}) ORDER BY grn_id, line_no", tuple(ids))
    return {"grn_ids": ids, "count": len(r), "lines": r}


if __name__ == "__main__":
    server.run("stdio")
