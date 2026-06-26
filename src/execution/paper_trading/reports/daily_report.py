"""
Daily HTML report generator — Stage 26.
Creates  reports/daily/YYYY-MM-DD_report.html  after each daily run.

PATH STRATEGY:
  REPORTS_DIR resolved relative to this file (project_root/reports/daily/).
"""

import logging
from datetime import date
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

_THIS_FILE   = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[4]
REPORTS_DIR  = PROJECT_ROOT / "reports" / "daily"


def generate_daily_report(
    today: date,
    snapshot: Dict,
    closed_trades: List[dict],
    new_positions: list,
) -> None:
    """Write a self-contained HTML daily report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"{today}_report.html"

    closed_rows = "".join(
        f"<tr><td>{t['stock']}</td><td>{t['direction']}</td>"
        f"<td>{t['quantity']}</td><td>₹{t['entry_price']:.2f}</td>"
        f"<td>₹{t['exit_price']:.2f}</td>"
        f"<td style='color:{'green' if t['realized_pnl']>=0 else 'red'}'>"
        f"₹{t['realized_pnl']:.0f}</td>"
        f"<td>{t['exit_reason']}</td><td>{t['days_held']}d</td></tr>"
        for t in closed_trades
    )

    new_rows = "".join(
        f"<tr><td>{p.stock}</td><td>{p.direction}</td>"
        f"<td>{p.quantity}</td><td>₹{p.entry_price:.2f}</td>"
        f"<td>₹{p.stop_price:.2f}</td><td>₹{p.target_price:.2f}</td></tr>"
        for p in new_positions
    )

    pnl_color = "green" if snapshot.get("total_pnl", 0) >= 0 else "red"
    total_value    = snapshot.get("total_value", 0)
    cash           = snapshot.get("cash", 0)
    total_pnl      = snapshot.get("total_pnl", 0)
    unrealized_pnl = snapshot.get("unrealized_pnl", 0)
    num_open       = snapshot.get("num_open_positions", 0)
    gross_exposure = snapshot.get("gross_exposure", 0)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paper Trading Report — {today}</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --accent: #38bdf8;
      --green: #22c55e; --red: #ef4444; --text: #e2e8f0; --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: var(--bg);
            color: var(--text); max-width: 1100px; margin: 40px auto; padding: 0 20px; }}
    h1 {{ color: var(--accent); font-size: 1.8rem; margin-bottom: 4px; }}
    h2 {{ color: var(--accent); font-size: 1.1rem; margin: 28px 0 12px;
          border-bottom: 1px solid #334155; padding-bottom: 8px; }}
    .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 28px; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; }}
    .metric {{ background: var(--card); border-radius: 10px; padding: 16px 22px;
               min-width: 150px; flex: 1; }}
    .metric .val {{ font-size: 1.5rem; font-weight: 700; }}
    .metric .lbl {{ font-size: 0.75rem; color: var(--muted); margin-top: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
    th {{ background: #334155; color: var(--accent); padding: 10px 14px; text-align: left; font-size: 0.8rem; }}
    td {{ padding: 9px 14px; border-bottom: 1px solid #1e293b; font-size: 0.85rem; }}
    tr:hover td {{ background: #1e293b; }}
    .green {{ color: var(--green); }}
    .red   {{ color: var(--red); }}
    .muted {{ color: var(--muted); font-size: 0.78rem; margin-top: 32px; text-align: center; }}
  </style>
</head>
<body>
  <h1>📊 Paper Trading Daily Report</h1>
  <p class="subtitle">{today} &nbsp;|&nbsp; NSE Power &amp; Renewable Energy Universe</p>

  <h2>Portfolio Summary</h2>
  <div class="metrics">
    <div class="metric"><div class="val">₹{total_value:,.0f}</div><div class="lbl">Total Value</div></div>
    <div class="metric"><div class="val">₹{cash:,.0f}</div><div class="lbl">Available Cash</div></div>
    <div class="metric"><div class="val {'green' if total_pnl>=0 else 'red'}">₹{total_pnl:,.0f}</div><div class="lbl">Total PnL</div></div>
    <div class="metric"><div class="val {'green' if unrealized_pnl>=0 else 'red'}">₹{unrealized_pnl:,.0f}</div><div class="lbl">Unrealized PnL</div></div>
    <div class="metric"><div class="val">{num_open}</div><div class="lbl">Open Positions</div></div>
    <div class="metric"><div class="val">{gross_exposure*100:.1f}%</div><div class="lbl">Gross Exposure</div></div>
  </div>

  <h2>Closed Trades Today ({len(closed_trades)})</h2>
  {'<p style="color:#94a3b8">No exits today.</p>' if not closed_trades else f'''
  <table><thead><tr>
    <th>Stock</th><th>Dir</th><th>Qty</th><th>Entry</th><th>Exit</th>
    <th>Realized PnL</th><th>Reason</th><th>Held</th>
  </tr></thead><tbody>{closed_rows}</tbody></table>'''}

  <h2>New Positions Opened Today ({len(new_positions)})</h2>
  {'<p style="color:#94a3b8">No new entries today.</p>' if not new_positions else f'''
  <table><thead><tr>
    <th>Stock</th><th>Dir</th><th>Qty</th><th>Entry</th><th>Stop</th><th>Target</th>
  </tr></thead><tbody>{new_rows}</tbody></table>'''}

  <p class="muted">Generated by Paper Trading Engine — Stage 26/27 &nbsp;|&nbsp; {today}</p>
</body>
</html>"""

    out.write_text(html, encoding="utf-8")
    logger.info("[Report] Saved → %s", out)
