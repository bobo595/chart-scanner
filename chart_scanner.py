from flask import Flask, jsonify, request, make_response
import requests
import pandas as pd
import numpy as np

app = Flask(__name__)

TWELVE_DATA_BASE = "https://api.twelvedata.com"

# ─── Indicator Calculations ───────────────────────────────────────────────────

def calc_moving_averages(closes):
    result = {}
    for period in [8, 20, 200]:
        if len(closes) >= period:
            ma = pd.Series(closes).rolling(window=period).mean().tolist()
            result[f'ma{period}'] = [round(v, 4) if not np.isnan(v) else None for v in ma]
        else:
            result[f'ma{period}'] = [None] * len(closes)
    return result


def calc_fibonacci(highs, lows):
    high = max(highs)
    low  = min(lows)
    diff = high - low
    return {
        'fib_0':   round(high, 4),
        'fib_236': round(high - 0.236 * diff, 4),
        'fib_382': round(high - 0.382 * diff, 4),
        'fib_500': round(high - 0.500 * diff, 4),
        'fib_618': round(high - 0.618 * diff, 4),
        'fib_786': round(high - 0.786 * diff, 4),
        'fib_100': round(low, 4),
    }


def calc_vwap(highs, lows, closes, volumes):
    # If all volumes are zero/missing, fall back to a simple typical-price average
    total_vol = sum(v for v in volumes if v and not np.isnan(v))
    if total_vol == 0:
        typical = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
        cum = np.cumsum(typical)
        return [round(cum[i] / (i + 1), 4) for i in range(len(typical))]

    typical    = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
    safe_vols  = [v if (v and not np.isnan(v)) else 0 for v in volumes]
    cum_tp_vol = np.cumsum([tp * v for tp, v in zip(typical, safe_vols)])
    cum_vol    = np.cumsum(safe_vols)
    return [round(tpv / cv, 4) if cv > 0 else None
            for tpv, cv in zip(cum_tp_vol, cum_vol)]


def calc_elliott_waves(closes):
    closes = pd.Series(closes)
    window = max(5, len(closes) // 20)
    pivots = []
    for i in range(window, len(closes) - window):
        seg = closes[i - window:i + window + 1]
        if closes[i] == seg.max():
            pivots.append({'index': i, 'price': round(float(closes[i]), 4), 'type': 'H'})
        elif closes[i] == seg.min():
            pivots.append({'index': i, 'price': round(float(closes[i]), 4), 'type': 'L'})
    deduped = []
    for p in pivots:
        if deduped and deduped[-1]['type'] == p['type']:
            if p['type'] == 'H' and p['price'] > deduped[-1]['price']:
                deduped[-1] = p
            elif p['type'] == 'L' and p['price'] < deduped[-1]['price']:
                deduped[-1] = p
        else:
            deduped.append(p)
    last_pivots = deduped[-8:] if len(deduped) >= 8 else deduped
    wave_labels = [{'index': p['index'], 'price': p['price'], 'type': p['type'],
                    'label': f"W{i+1}"} for i, p in enumerate(last_pivots)]
    if len(deduped) >= 2:
        last, prev = deduped[-1], deduped[-2]
        if last['type'] == 'H' and last['price'] > prev.get('price', 0):
            phase = 'Impulse Upward'
        elif last['type'] == 'L' and last['price'] < prev.get('price', float('inf')):
            phase = 'Corrective Downward'
        elif last['type'] == 'H':
            phase = 'Potential Top'
        else:
            phase = 'Potential Bottom'
    else:
        phase = 'Insufficient Data'
    return {'pivots': wave_labels, 'phase': phase}


# Known price ranges for auto-scaling (min, max expected price in USD)
PRICE_RANGES = {
    'XAUUSD': (1000, 6000),
    'XAGUSD': (10,   100),
    'GOLD':   (1000, 6000),
    'SILVER': (10,   100),
}

def get_realtime_price(symbol, api_key):
    try:
        r = requests.get(f"{TWELVE_DATA_BASE}/quote",
                         params={'symbol': symbol, 'apikey': api_key},
                         timeout=10)
        data = r.json()
        price = float(data.get('close') or data.get('price') or 0)
        return price if price > 0 else None
    except Exception:
        return None


def fix_scale(df, symbol, realtime_price=None):
    sym_key = symbol.upper().replace('/', '').replace(':', '')
    last_close = df['close'].iloc[-1]
    if last_close <= 0:
        return df

    if realtime_price and realtime_price > 0:
        ratio = realtime_price / last_close
        if 0.5 < ratio < 2:
            return df
        import math
        factor = 10 ** round(math.log10(ratio))
        if 0.1 <= factor <= 1000:
            for col in ['open', 'high', 'low', 'close']:
                df[col] = df[col] * factor
        return df

    for key, (lo, hi) in PRICE_RANGES.items():
        if key in sym_key:
            if last_close < lo:
                factor = round(lo / last_close / 10) * 10
                if factor > 1:
                    for col in ['open', 'high', 'low', 'close']:
                        df[col] = df[col] * factor
            elif last_close > hi:
                factor = round(last_close / hi / 10) * 10
                if factor > 1:
                    for col in ['open', 'high', 'low', 'close']:
                        df[col] = df[col] / factor
            break

    return df


def fetch_twelvedata(symbol, interval, api_key, outputsize=300):
    realtime_price = get_realtime_price(symbol, api_key)
    if realtime_price:
        sym_key = symbol.upper().replace('/', '').replace(':', '')
        for key, (lo, hi) in PRICE_RANGES.items():
            if key in sym_key:
                if realtime_price < lo:
                    import math
                    factor = 10 ** round(math.log10(lo / realtime_price))
                    realtime_price = realtime_price * factor
                break

    resp = requests.get(f"{TWELVE_DATA_BASE}/time_series", params={
        'symbol': symbol, 'interval': interval,
        'outputsize': outputsize, 'apikey': api_key, 'format': 'JSON'
    }, timeout=15)
    data = resp.json()
    if 'values' not in data:
        raise ValueError(data.get('message', 'Failed to fetch data from Twelve Data'))

    df = pd.DataFrame(data['values']).rename(columns={'datetime': 'date'})
    for col in ['open', 'high', 'low', 'close']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # ── volume fix: column may be absent (forex/metals) or all NaN ──
    if 'volume' not in df.columns:
        df['volume'] = 0.0
    else:
        df['volume'] = pd.to_numeric(df['volume'], errors='coerce').fillna(0.0)

    df = df.sort_values('date').reset_index(drop=True)
    df = fix_scale(df, symbol, realtime_price)
    return df


# ─── HTML (inlined) ───────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WaveScope — Chart Scanner</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/chartjs-plugin-annotation/3.0.1/chartjs-plugin-annotation.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:      #080c14; --surface: #0d1220; --border: #1a2540;
    --accent:  #00e5ff; --green:   #00ff88; --red:    #ff3366;
    --gold:    #ffd166; --purple:  #b44fff; --muted:  #4a5a7a;
    --text:    #c8d8f0; --heading: #eaf2ff;
    --ma8:#00e5ff; --ma20:#ffd166; --ma200:#ff3366; --vwap:#00ff88; --fib:#b44fff;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    background:var(--bg); color:var(--text);
    font-family:'Space Mono',monospace; font-size:13px;
    min-height:100vh; overflow-x:hidden;
  }
  body::before {
    content:''; position:fixed; inset:0;
    background-image:
      linear-gradient(rgba(0,229,255,.02) 1px,transparent 1px),
      linear-gradient(90deg,rgba(0,229,255,.02) 1px,transparent 1px);
    background-size:40px 40px; pointer-events:none; z-index:0;
  }
  .app { position:relative; z-index:1; display:flex; flex-direction:column; min-height:100vh; }
  header {
    padding:18px 32px; border-bottom:1px solid var(--border);
    display:flex; align-items:center; gap:16px;
    background:linear-gradient(90deg,rgba(0,229,255,.04),transparent);
  }
  .logo { font-family:'Syne',sans-serif; font-size:22px; font-weight:800; color:var(--accent); letter-spacing:-0.5px; }
  .logo span { color:var(--heading); }
  .tagline { font-size:11px; color:var(--muted); margin-top:2px; letter-spacing:2px; text-transform:uppercase; }
  .header-badge {
    margin-left:auto; background:rgba(0,255,136,.1);
    border:1px solid rgba(0,255,136,.3); color:var(--green);
    padding:4px 12px; font-size:10px; letter-spacing:2px; text-transform:uppercase;
  }
  main { display:grid; grid-template-columns:300px 1fr; flex:1; }
  sidebar {
    display:flex; flex-direction:column; gap:20px;
    border-right:1px solid var(--border); padding:24px 20px;
    background:rgba(13,18,32,.6);
  }
  .section-label { font-size:9px; letter-spacing:3px; text-transform:uppercase; color:var(--muted); margin-bottom:8px; }
  .input-group { display:flex; flex-direction:column; gap:6px; }
  input[type="text"], select {
    background:var(--bg); border:1px solid var(--border); color:var(--heading);
    padding:10px 12px; font-family:'Space Mono',monospace; font-size:12px;
    outline:none; transition:border-color 0.2s; width:100%;
  }
  input[type="text"]:focus, select:focus { border-color:var(--accent); }
  input[type="text"]::placeholder { color:var(--muted); }
  .symbol-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; }
  .sym-btn {
    background:var(--bg); border:1px solid var(--border); color:var(--muted);
    padding:6px 4px; font-family:'Space Mono',monospace; font-size:10px;
    cursor:pointer; text-align:center; transition:all 0.15s;
  }
  .sym-btn:hover { border-color:var(--accent); color:var(--accent); }
  .sym-btn.active { border-color:var(--accent); color:var(--accent); background:rgba(0,229,255,.08); }
  .scan-btn {
    background:var(--accent); color:#000; border:none; padding:14px;
    font-family:'Syne',sans-serif; font-weight:800; font-size:14px;
    letter-spacing:2px; text-transform:uppercase; cursor:pointer;
    transition:all 0.2s; width:100%;
  }
  .scan-btn:hover { background:#fff; transform:translateY(-1px); }
  .scan-btn:active { transform:translateY(0); }
  .scan-btn:disabled { background:var(--muted); cursor:not-allowed; transform:none; }
  .signal-row {
    display:flex; justify-content:space-between; align-items:center;
    padding:8px 0; border-bottom:1px solid rgba(255,255,255,.04);
  }
  .signal-name { color:var(--muted); font-size:11px; }
  .signal-val  { color:var(--heading); font-size:11px; }
  .signal-badge { font-size:9px; letter-spacing:1.5px; padding:2px 8px; text-transform:uppercase; }
  .ABOVE { background:rgba(0,255,136,.15); color:var(--green); border:1px solid rgba(0,255,136,.3); }
  .BELOW { background:rgba(255,51,102,.15); color:var(--red);   border:1px solid rgba(255,51,102,.3); }
  .elliott-phase {
    padding:12px; border:1px solid var(--border);
    background:rgba(180,79,255,.06); font-size:11px; line-height:1.6;
  }
  .elliott-phase .phase-label { color:var(--purple); font-size:9px; letter-spacing:2px; text-transform:uppercase; margin-bottom:4px; }
  .elliott-phase .phase-val   { color:var(--heading); font-weight:700; }
  .fib-prox { padding:12px; border:1px solid var(--border); background:rgba(255,209,102,.04); }
  .fib-prox .fib-label { color:var(--gold); font-size:9px; letter-spacing:2px; text-transform:uppercase; margin-bottom:4px; }
  .fib-prox .fib-val   { color:var(--heading); }
  .chart-area { display:flex; flex-direction:column; padding:24px; gap:16px; overflow-y:auto; }
  .chart-header { display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; }
  .chart-symbol { font-family:'Syne',sans-serif; font-size:28px; font-weight:800; color:var(--heading); }
  .chart-price  { font-size:22px; color:var(--accent); }
  .chart-meta   { font-size:11px; color:var(--muted); margin-left:auto; }
  .chart-wrap { background:var(--surface); border:1px solid var(--border); padding:16px; position:relative; }
  .chart-wrap canvas { max-height:380px; }
  .legend { display:flex; gap:16px; flex-wrap:wrap; padding:8px 0; }
  .legend-item { display:flex; align-items:center; gap:6px; font-size:10px; color:var(--muted); letter-spacing:1px; text-transform:uppercase; }
  .legend-dot { width:10px; height:3px; border-radius:2px; }
  .fib-levels { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; }
  .fib-card { background:var(--surface); border:1px solid rgba(180,79,255,.2); padding:10px 12px; }
  .fib-card .fib-name  { font-size:9px; color:var(--purple); letter-spacing:2px; text-transform:uppercase; }
  .fib-card .fib-price { font-size:14px; color:var(--heading); margin-top:4px; font-weight:700; }
  .vol-wrap { background:var(--surface); border:1px solid var(--border); padding:16px; }
  .vol-wrap canvas { max-height:100px; }
  .status-msg { display:flex; align-items:center; justify-content:center; height:300px; font-size:13px; color:var(--muted); flex-direction:column; gap:12px; }
  .spinner { width:28px; height:28px; border:2px solid var(--border); border-top-color:var(--accent); border-radius:50%; animation:spin 0.7s linear infinite; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .error-msg { color:var(--red); text-align:center; padding:12px; border:1px solid rgba(255,51,102,.2); background:rgba(255,51,102,.05); }
  .placeholder-art { display:flex; align-items:center; justify-content:center; height:340px; flex-direction:column; gap:12px; color:var(--muted); border:1px dashed var(--border); }
  .placeholder-art .big { font-family:'Syne',sans-serif; font-size:48px; color:rgba(0,229,255,.1); }
  .vol-unavail { font-size:10px; color:var(--muted); text-align:center; padding:12px; letter-spacing:1px; text-transform:uppercase; }
  @media (max-width:900px) {
    main { grid-template-columns:1fr; }
    sidebar { border-right:none; border-bottom:1px solid var(--border); }
    .fib-levels { grid-template-columns:repeat(2,1fr); }
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div>
      <div class="logo">Wave<span>Scope</span></div>
      <div class="tagline">Technical Chart Scanner</div>
    </div>
    <div class="header-badge">Twelve Data · Free Tier</div>
  </header>
  <main>
    <sidebar>
      <div>
        <div class="section-label">API Key</div>
        <input type="text" id="apiKey" placeholder="Your Twelve Data API key…">
        <div style="font-size:10px;color:var(--muted);margin-top:6px;">
          Free at <a href="https://twelvedata.com" target="_blank" style="color:var(--accent)">twelvedata.com</a> — 8 req/min
        </div>
      </div>
      <div>
        <div class="section-label">Symbol</div>
        <div class="input-group">
          <input type="text" id="symbolInput" placeholder="e.g. XAU/USD, BTC/USD…" value="XAU/USD">
          <div class="section-label" style="margin-top:8px">Quick Select</div>
          <div class="symbol-grid" id="symbolGrid"></div>
        </div>
      </div>
      <div>
        <div class="section-label">Interval</div>
        <select id="intervalSel">
          <option value="1min">1 Minute</option>
          <option value="5min">5 Minutes</option>
          <option value="15min">15 Minutes</option>
          <option value="1h">1 Hour</option>
          <option value="4h">4 Hours</option>
          <option value="1day" selected>1 Day</option>
          <option value="1week">1 Week</option>
        </select>
      </div>
      <button class="scan-btn" id="scanBtn" onclick="runScan()">&#9889; Scan Chart</button>
      <div id="signalsPanel" style="display:none">
        <div class="section-label">Indicator Signals</div>
        <div id="signalsList"></div>
      </div>
      <div id="elliottPanel" style="display:none" class="elliott-phase">
        <div class="phase-label">Elliott Wave Phase</div>
        <div class="phase-val" id="elliottPhase">—</div>
        <div style="font-size:10px;color:var(--muted);margin-top:4px" id="elliottWaves"></div>
      </div>
      <div id="fibProxPanel" style="display:none" class="fib-prox">
        <div class="fib-label">Nearest Fibonacci Level</div>
        <div id="fibProxVal" class="fib-val"></div>
      </div>
    </sidebar>
    <div class="chart-area" id="chartArea">
      <div class="chart-header" id="chartHeader" style="display:none">
        <div class="chart-symbol" id="chartSymbol"></div>
        <div class="chart-price"  id="chartPrice"></div>
        <div class="chart-meta"   id="chartMeta"></div>
      </div>
      <div id="mainStatus">
        <div class="placeholder-art">
          <div class="big">&#12316;</div>
          <div>Enter your API key, choose a symbol and hit Scan</div>
          <div style="font-size:10px;color:var(--muted)">Elliott Waves · MA 8/20/200 · VWAP · Fibonacci</div>
        </div>
      </div>
      <div id="mainChart" style="display:none">
        <div class="chart-wrap">
          <div class="legend">
            <div class="legend-item"><div class="legend-dot" style="background:var(--heading)"></div>Close</div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--ma8)"></div>MA 8</div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--ma20)"></div>MA 20</div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--ma200)"></div>MA 200</div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--vwap)"></div>VWAP</div>
            <div class="legend-item"><div class="legend-dot" style="background:var(--fib)"></div>Fibonacci</div>
          </div>
          <canvas id="priceChart"></canvas>
        </div>
        <div class="vol-wrap" style="margin-top:8px">
          <div class="section-label">Volume</div>
          <div id="volChartWrap"><canvas id="volChart"></canvas></div>
        </div>
        <div style="margin-top:16px">
          <div class="section-label">Fibonacci Retracement Levels</div>
          <div class="fib-levels" id="fibLevels"></div>
        </div>
      </div>
    </div>
  </main>
</div>
<script>
let priceChartInst = null;
let volChartInst   = null;

const SYMBOLS = ['XAU/USD','XAG/USD','BTC/USD','ETH/USD','EUR/USD','GBP/USD',
                 'AAPL','MSFT','NVDA','TSLA','SPY','QQQ',
                 'AMZN','META','GOOGL','JPM','AMD','WMT','DIS','NFLX'];

(function initSymbolGrid() {
  const grid = document.getElementById('symbolGrid');
  SYMBOLS.forEach(s => {
    const btn = document.createElement('button');
    btn.className = 'sym-btn';
    btn.textContent = s;
    btn.onclick = () => {
      document.querySelectorAll('.sym-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('symbolInput').value = s;
    };
    grid.appendChild(btn);
  });
})();

function showStatus(html) {
  document.getElementById('mainStatus').innerHTML = html;
  document.getElementById('mainStatus').style.display = '';
  document.getElementById('mainChart').style.display  = 'none';
  document.getElementById('chartHeader').style.display = 'none';
}

async function runScan() {
  const apiKey   = document.getElementById('apiKey').value.trim();
  const symbol   = document.getElementById('symbolInput').value.trim();
  const interval = document.getElementById('intervalSel').value;
  const btn      = document.getElementById('scanBtn');
  if (!apiKey)  return showStatus('<div class="error-msg">&#9888; Please enter your Twelve Data API key.</div>');
  if (!symbol)  return showStatus('<div class="error-msg">&#9888; Please enter a symbol.</div>');
  btn.disabled = true;
  btn.textContent = 'Scanning\u2026';
  showStatus('<div class="status-msg"><div class="spinner"></div><div>Fetching ' + symbol + ' data\u2026</div></div>');
  try {
    const resp = await fetch('/api/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ symbol, interval, api_key: apiKey })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Server error');
    renderResults(data);
  } catch (e) {
    showStatus('<div class="error-msg" style="margin:24px">&#9888; ' + e.message + '</div>');
  } finally {
    btn.disabled = false;
    btn.textContent = '\u26a1 Scan Chart';
  }
}

function renderResults(d) {
  document.getElementById('chartSymbol').textContent = d.symbol;
  const displayPrice = d.realtime_price || d.last_close;
  document.getElementById('chartPrice').textContent  = '$' + displayPrice.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
  document.getElementById('chartMeta').textContent   = d.interval.toUpperCase() + ' \xb7 ' + d.data_points + ' bars \xb7 Twelve Data';
  document.getElementById('chartHeader').style.display = '';
  document.getElementById('mainStatus').style.display = 'none';
  document.getElementById('mainChart').style.display  = '';
  drawPriceChart(d);
  drawVolChart(d);
  renderFibLevels(d.indicators.fibonacci);
  renderSignals(d.signals);
  renderElliott(d.indicators.elliott);
  renderFibProx(d.fib_proximity, d.last_close);
}

function drawPriceChart(d) {
  const ctx = document.getElementById('priceChart').getContext('2d');
  if (priceChartInst) priceChartInst.destroy();
  const ind = d.indicators, closes = d.ohlcv.close, dates = d.dates;
  const step = closes.length > 200 ? Math.ceil(closes.length / 200) : 1;
  const idx  = Array.from({length: closes.length}, (_, i) => i).filter(i => i % step === 0);
  const sl   = arr => idx.map(i => arr[i]);
  const fibColors = { fib_0:'#b44fff',fib_236:'#9333cc',fib_382:'#7a1ab0',fib_500:'#6200a0',fib_618:'#7a1ab0',fib_786:'#9333cc',fib_100:'#b44fff' };
  const fibLabels = { fib_0:'0%',fib_236:'23.6%',fib_382:'38.2%',fib_500:'50%',fib_618:'61.8%',fib_786:'78.6%',fib_100:'100%' };
  const annotations = {};
  Object.entries(d.indicators.fibonacci).forEach(([k, v]) => {
    annotations[k] = { type:'line', yMin:v, yMax:v, borderColor:fibColors[k]||'#b44fff', borderWidth:1, borderDash:[4,4],
      label:{ display:true, content:fibLabels[k]+' '+v, position:'start', backgroundColor:'rgba(180,79,255,.2)',
              color:'#b44fff', font:{size:9,family:'Space Mono'}, padding:3 } };
  });
  ind.elliott.pivots.slice(-6).forEach((p, i) => {
    annotations['ew_'+i] = { type:'point', xValue:dates[p.index], yValue:p.price, backgroundColor:'#00e5ff', radius:5,
      label:{ display:true, content:p.label, color:'#00e5ff', font:{size:9,family:'Space Mono'},
              yAdjust:p.type==='H'?-16:14, backgroundColor:'transparent' } };
  });
  priceChartInst = new Chart(ctx, {
    type: 'line',
    data: { labels: sl(dates), datasets: [
      { label:'Close',  data:sl(closes),                    borderColor:'#eaf2ff', borderWidth:1.5, pointRadius:0, tension:0.1, fill:{target:'origin',above:'rgba(0,229,255,.03)'} },
      { label:'MA 8',   data:sl(ind.moving_averages.ma8),   borderColor:'#00e5ff', borderWidth:1.5, pointRadius:0, tension:0 },
      { label:'MA 20',  data:sl(ind.moving_averages.ma20),  borderColor:'#ffd166', borderWidth:1.5, pointRadius:0, tension:0 },
      { label:'MA 200', data:sl(ind.moving_averages.ma200), borderColor:'#ff3366', borderWidth:2,   pointRadius:0, tension:0 },
      { label:'VWAP',   data:sl(ind.vwap),                  borderColor:'#00ff88', borderWidth:1.5, pointRadius:0, tension:0, borderDash:[6,3] },
    ]},
    options: {
      responsive:true, interaction:{mode:'index',intersect:false},
      plugins: { legend:{display:false}, annotation:{annotations},
        tooltip:{ backgroundColor:'#0d1220', borderColor:'#1a2540', borderWidth:1,
                  titleColor:'#00e5ff', bodyColor:'#c8d8f0',
                  titleFont:{family:'Space Mono',size:11}, bodyFont:{family:'Space Mono',size:11} } },
      scales: {
        x:{ display:true, ticks:{color:'#4a5a7a',font:{size:9},maxTicksLimit:8}, grid:{color:'#0f1a2e'} },
        y:{ display:true, ticks:{color:'#4a5a7a',font:{size:9}}, grid:{color:'#0f1a2e'}, position:'right' }
      }
    }
  });
}

function drawVolChart(d) {
  const wrap = document.getElementById('volChartWrap');
  const vols  = d.ohlcv.volume;
  const hasVol = vols && vols.some(v => v > 0);

  if (!hasVol) {
    wrap.innerHTML = '<div class="vol-unavail">Volume not available for this instrument</div>';
    return;
  }

  wrap.innerHTML = '<canvas id="volChart"></canvas>';
  const ctx = document.getElementById('volChart').getContext('2d');
  if (volChartInst) volChartInst.destroy();
  const dates = d.dates, closes = d.ohlcv.close, opens = d.ohlcv.open;
  const step = vols.length > 200 ? Math.ceil(vols.length / 200) : 1;
  const idx  = Array.from({length: vols.length}, (_, i) => i).filter(i => i % step === 0);
  volChartInst = new Chart(ctx, {
    type: 'bar',
    data: { labels: idx.map(i => dates[i]),
            datasets: [{ label:'Volume', data:idx.map(i=>vols[i]),
                         backgroundColor:idx.map(i=>closes[i]>=opens[i]?'rgba(0,255,136,.5)':'rgba(255,51,102,.5)'), borderWidth:0 }] },
    options: { responsive:true,
      plugins:{ legend:{display:false}, tooltip:{enabled:false} },
      scales:{ x:{display:false},
               y:{display:true, ticks:{color:'#4a5a7a',font:{size:9},maxTicksLimit:3,
                    callback:v=>v>1e6?(v/1e6).toFixed(1)+'M':v}, grid:{color:'#0f1a2e'}, position:'right'} } }
  });
}

function renderFibLevels(fibs) {
  const labels = {fib_0:'0%',fib_236:'23.6%',fib_382:'38.2%',fib_500:'50%',fib_618:'61.8%',fib_786:'78.6%',fib_100:'100%'};
  document.getElementById('fibLevels').innerHTML = Object.entries(fibs).map(([k,v]) =>
    `<div class="fib-card"><div class="fib-name">${labels[k]||k}</div>
     <div class="fib-price">${Number(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:4})}</div></div>`
  ).join('');
}

function renderSignals(signals) {
  document.getElementById('signalsList').innerHTML = signals.map(s =>
    `<div class="signal-row">
       <span class="signal-name">${s.indicator}</span>
       <span class="signal-val">${s.value}</span>
       <span class="signal-badge ${s.signal}">${s.signal}</span>
     </div>`).join('');
  document.getElementById('signalsPanel').style.display = signals.length ? '' : 'none';
}

function renderElliott(elliott) {
  document.getElementById('elliottPanel').style.display = '';
  document.getElementById('elliottPhase').textContent = elliott.phase;
  document.getElementById('elliottWaves').textContent =
    elliott.pivots.slice(-6).map(p => p.label+'('+p.type+')').join(' \u2192 ') || 'No pivots detected';
}

function renderFibProx(prox, lastClose) {
  if (!prox) return;
  const labels = {fib_0:'0%',fib_236:'23.6%',fib_382:'38.2%',fib_500:'50%',fib_618:'61.8%',fib_786:'78.6%',fib_100:'100%'};
  document.getElementById('fibProxPanel').style.display = '';
  document.getElementById('fibProxVal').innerHTML =
    `<strong>${labels[prox.level]||prox.level}</strong> at $${prox.price}<br>
     <span style="color:var(--muted)">Price $${lastClose} \xb7 ${prox.distance_pct}% away</span>`;
}

document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !document.getElementById('scanBtn').disabled) runScan();
});
</script>
</body>
</html>"""


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return make_response(HTML, 200, {'Content-Type': 'text/html'})


@app.route('/api/scan', methods=['POST'])
def scan():
    body     = request.get_json()
    symbol   = body.get('symbol', 'AAPL').upper().strip()
    interval = body.get('interval', '1day')
    api_key  = body.get('api_key', '').strip()

    if not api_key:
        return jsonify({'error': 'Please enter your Twelve Data API key.'}), 400

    try:
        df = fetch_twelvedata(symbol, interval, api_key)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    realtime_price = get_realtime_price(symbol, api_key)

    closes  = df['close'].tolist()
    highs   = df['high'].tolist()
    lows    = df['low'].tolist()
    volumes = df['volume'].tolist()   # always present now, zeros for no-volume instruments
    dates   = df['date'].tolist()

    mas     = calc_moving_averages(closes)
    fibs    = calc_fibonacci(highs, lows)
    vwap    = calc_vwap(highs, lows, closes, volumes)
    elliott = calc_elliott_waves(closes)

    last_close = closes[-1]
    signals = []
    for period in [8, 20, 200]:
        last_ma = next((v for v in reversed(mas[f'ma{period}']) if v is not None), None)
        if last_ma:
            signals.append({'indicator': f'MA{period}', 'value': round(last_ma, 4),
                            'signal': 'ABOVE' if last_close > last_ma else 'BELOW'})

    last_vwap = next((v for v in reversed(vwap) if v is not None), None)
    if last_vwap:
        signals.append({'indicator': 'VWAP', 'value': last_vwap,
                        'signal': 'ABOVE' if last_close > last_vwap else 'BELOW'})

    fib_proximity, min_dist = None, float('inf')
    for name, level in fibs.items():
        dist = abs(last_close - level)
        if dist < min_dist:
            min_dist = dist
            fib_proximity = {'level': name, 'price': level,
                             'distance_pct': round(dist / last_close * 100, 2)}

    return jsonify({
        'symbol': symbol, 'interval': interval, 'dates': dates,
        'ohlcv': {'open': df['open'].round(4).tolist(), 'high': highs,
                  'low': lows, 'close': closes, 'volume': volumes},
        'indicators': {'moving_averages': mas, 'vwap': vwap,
                       'fibonacci': fibs, 'elliott': elliott},
        'signals': signals, 'fib_proximity': fib_proximity,
        'last_close': round(last_close, 4), 'data_points': len(closes),
        'realtime_price': round(realtime_price, 4) if realtime_price else round(last_close, 4),
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)