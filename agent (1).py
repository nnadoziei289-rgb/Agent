"""
Research agent: ranks gambles, trades and long-term investments with historical (backtest) success rates,
studies the underlying math, market/gambling history and habits of successful figures, and runs a paper-trading bot.

Setup:   pip install -r requirements.txt
         export ANTHROPIC_API_KEY=...   (study, ask, report)
         export ODDS_API_KEY=...        (optional, sportsbook value bets)

Usage:   python agent.py                      full scan + report
         python agent.py study [--force]      build notes/ from Wikipedia + arXiv
         python agent.py ask "<question>"     answer from notes/
         python agent.py patterns             empirical market/gambling pattern study
         python agent.py bot                  one paper-trading step (state in bot_state.json)
         python agent.py bet <odds> <prob>    value-bet check + Kelly fraction
         python agent.py size <TICKER> <acct> ATR-based position size
"""
import glob
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import beta as beta_dist
from scipy.stats import ttest_1samp
from statsmodels.tsa.stattools import coint

MODEL = "claude-sonnet-5-5"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

# app.py only unlocks the study room when ANTHROPIC_API_KEY exists, so a placeholder lets a Gemini-only setup through
if os.getenv("GEMINI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
    os.environ["ANTHROPIC_API_KEY"] = "unused"
COST = 0.001

UNIVERSE = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "JPM", "V", "MA", "UNH", "LLY", "COST",
            "WMT", "HD", "PG", "KO", "PEP", "XOM", "CVX", "ORCL", "NFLX", "AMD", "CRM", "ADBE", "BRK-B", "JNJ",
            "ABBV", "MRK"]

PAIRS = [("KO", "PEP"), ("XOM", "CVX"), ("V", "MA"), ("MSFT", "GOOGL"), ("AMD", "NVDA"), ("ABBV", "MRK"),
         ("JNJ", "MRK"), ("PG", "KO")]

DISCLAIMER = ("Percentages are historical backtest win rates (Wilson 95% lower bound), not forecasts. "
              "Gambling outcomes are independent random events: no strategy beats a negative house edge. "
              "Not financial advice.")

# (game, bet, P(win), P(push), expected value per $1 staked); standard published house edges
GAMBLES = [
    ("Blackjack (basic strategy)", "Hand", 0.424, 0.085, -0.005),
    ("Craps", "Pass line", 0.4929, 0.0, -0.0141),
    ("Baccarat", "Banker (5% commission)", 0.4586, 0.0952, -0.0106),
    ("Baccarat", "Player", 0.4462, 0.0952, -0.0124),
    ("Roulette (European)", "Red/Black", 18/37, 0.0, -1/37),
    ("Roulette (American)", "Red/Black", 18/38, 0.0, -2/38),
    ("Roulette (American)", "Straight number", 1/38, 0.0, -2/38),
    ("Powerball", "Jackpot", 1/292_201_338, 0.0, -0.5),
    ("Powerball", "Any prize", 1/24.87, 0.0, -0.5),
]

TOPICS = ["Geometric Brownian motion", "Ornstein–Uhlenbeck process", "Kelly criterion", "Bayesian inference",
          "Markov chain", "Cointegration", "Hurst exponent", "Value at risk", "Expected shortfall", "Sharpe ratio",
          "Monte Carlo method", "Black–Scholes model", "Hidden Markov model", "Kalman filter", "Stochastic calculus",
          "Random walk hypothesis", "Efficient-market hypothesis", "Gambler's ruin", "Overfitting",
          "Algorithmic trading", "High-frequency trading", "Market maker", "Order book", "Statistical arbitrage",
          "Backtesting", "Slippage (finance)", "Volume-weighted average price", "Time-weighted average price",
          "Pairs trade", "Trend following", "Momentum (finance)", "Mean reversion (finance)"]
HISTORY = ["Tulip mania", "South Sea Bubble", "Wall Street Crash of 1929", "Great Depression", "Black Monday (1987)",
           "Dot-com bubble", "Late-2000s financial crisis", "2010 flash crash", "Long-Term Capital Management",
           "Knight Capital Group", "GameStop short squeeze", "Turtle trading", "Renaissance Technologies",
           "Medallion Fund", "Jane Street Capital", "Citadel LLC", "Two Sigma", "D. E. Shaw & Co.",
           "History of gambling", "Gambler's fallacy", "Martingale (betting system)", "MIT Blackjack Team",
           "The Eudaemonic Pie", "Sports betting", "Problem gambling"]
FIGURES = ["Warren Buffett", "Charlie Munger", "Benjamin Graham", "Peter Lynch", "John Templeton", "John Bogle",
           "Ray Dalio", "George Soros", "Stanley Druckenmiller", "Paul Tudor Jones", "Jesse Livermore",
           "Jim Simons", "Richard Dennis", "Edward O. Thorp", "Michael Burry", "Howard Marks", "Seth Klarman",
           "David Tepper"]
ARXIV_QUERIES = ["optimal execution algorithmic trading", "pairs trading cointegration", "backtest overfitting",
                 "momentum strategy returns", "Kelly criterion portfolio", "market making limit order book"]
PROMPTS = {
    "concepts": ("Write a study note using only the source text; tag anything beyond it [general knowledge]. "
                 "Sections: Definition, Formulas, How strategies and trading bots use it, Failure modes."),
    "history": ("Write a history note using only the source text; tag anything beyond it [general knowledge]. "
                "Sections: What happened, Key dates, Causes, Warning signs, Aftermath, Recurring pattern."),
    # Wikipedia rarely documents daily routines, so absent habits must be reported as absent, not invented
    "figures": ("Write a profile using only the source text; tag anything beyond it [general knowledge]. "
                "Sections: Strategy and style, Documented habits and routines, Risk rules, Notable mistakes, Results. "
                "Write 'not documented in source' for any section the source does not support."),
}


# ---------- language model ----------
def has_llm():
    key = os.getenv("ANTHROPIC_API_KEY")
    return bool(os.getenv("GEMINI_API_KEY") or (key and key != "unused"))


def llm(system, content, max_tokens=800):
    if os.getenv("GEMINI_API_KEY"):
        import requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": content}]}],
                "generationConfig": {"maxOutputTokens": max_tokens*4}}
        for attempt in range(6):
            r = requests.post(url, params={"key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=90)
            if r.status_code in (429, 503):
                time.sleep(15*(attempt + 1))
                continue
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        raise RuntimeError("Gemini is busy or the free limit was reached. Try again in a few minutes.")
    import anthropic
    msg = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                                                messages=[{"role": "user", "content": content}])
    return msg.content[0].text


# ---------- math toolkit ----------
def wilson_lower(wins, n, z=1.96):
    if n == 0:
        return 0.0
    p = wins/n
    return (p + z*z/(2*n) - z*math.sqrt((p*(1 - p) + z*z/(4*n))/n))/(1 + z*z/n)


def kelly(decimal_odds, p):
    b = decimal_odds - 1
    return max(0.0, (b*p - (1 - p))/b)


def value_bet(decimal_odds, model_prob):
    ev = model_prob*decimal_odds - 1
    return {"ev_per_unit": round(ev, 4), "kelly_fraction": round(kelly(decimal_odds, model_prob), 4), "bet": ev > 0}


def ou_half_life(spread):
    df = pd.concat([spread.shift(1), spread.diff()], axis=1).dropna()
    slope = np.polyfit(df.iloc[:, 0], df.iloc[:, 1], 1)[0]
    return -math.log(2)/slope if slope < 0 else np.inf


def hurst(close, lags=range(2, 100)):
    log_p = np.log(close)
    tau = [log_p.diff(lag).dropna().std() for lag in lags]
    return np.polyfit(np.log(list(lags)), np.log(tau), 1)[0]


def var_cvar(returns, alpha=0.05):
    q = np.quantile(returns, alpha)
    return q, returns[returns <= q].mean()


def gbm_monte_carlo(close, years=1, n=5000, seed=0):
    # iid-normal log returns understate fat tails: treat p_gain as optimistic
    r = np.log(close).diff().dropna()
    steps = int(252*years)
    noise = np.random.default_rng(seed).standard_normal((n, steps))
    sims = close.iloc[-1]*np.exp((r.mean() + r.std()*noise).sum(axis=1))
    return {"p_gain": float((sims > close.iloc[-1]).mean()), "p5": float(np.quantile(sims, .05)),
            "p50": float(np.quantile(sims, .5)), "p95": float(np.quantile(sims, .95))}


def atr(df, n=14):
    tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(),
                    (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().iloc[-1]


def position_size(account, price, atr_value, risk=0.01, atr_mult=2):
    stop = price - atr_mult*atr_value
    return {"shares": int(account*risk//(price - stop)), "stop": round(float(stop), 2)}


# ---------- trading strategies ----------
def state(entry, exit_):
    s, out = 0, []
    for e, x in zip(entry.values, exit_.values):
        if s == 0 and e:
            s = 1
        elif s == 1 and x:
            s = 0
        out.append(s)
    return pd.Series(out, index=entry.index)


def rsi(close, n=2):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100/(1 + up/dn)


def strategies(c):
    def sma(n):
        return c.rolling(n).mean()

    mom = c.shift(21)/c.shift(252) - 1
    return {
        "Trend (50/200 SMA cross)": state(sma(50) > sma(200), sma(50) < sma(200)),
        "Mean reversion (RSI2, Connors)": state((rsi(c) < 10) & (c > sma(200)), c > sma(5)),
        "Breakout (Donchian 55/20, Turtles)": state(c >= c.shift(1).rolling(55).max(),
                                                    c <= c.shift(1).rolling(20).min()),
        "Momentum (12-1, Jegadeesh-Titman)": state((mom > 0) & (c > sma(200)), mom < 0),
    }


def backtest(c, pos, split=0.7):
    p = pos.shift(1).fillna(0)
    ch = p.diff().fillna(p)
    entries, exits = c[ch == 1], c[ch == -1]
    cut = c.index[int(len(c)*split)]
    rows = []
    for t, px in entries.items():
        later = exits[exits.index > t]
        if len(later):
            rows.append((t, later.iloc[0]/px - 1 - 2*COST))
    if not rows:
        return None
    r = np.array([x for _, x in rows])
    oos = np.array([x for t, x in rows if t >= cut])
    n, wins = len(r), int((r > 0).sum())
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": n, "win_rate": wins/n, "p_success": wilson_lower(wins, n),
            "p_bayes_5pct": float(beta_dist.ppf(0.05, 1 + wins, 1 + n - wins)),
            "oos_trades": len(oos), "oos_win_rate": (oos > 0).mean() if len(oos) else np.nan,
            "avg_return": r.mean(), "profit_factor": gains/losses if losses > 0 else float("inf")}


def active_signal(pos, days=3):
    return pos.iloc[-1] == 1 and pos.iloc[-1 - days:-1].min() == 0


# ---------- valuation and projection ----------
def growth_profile(tk, info):
    est = []
    try:
        ge = tk.growth_estimates.iloc[:, 0]
        for k in ("LTG", "+5y", "+1y"):
            if k in ge.index and pd.notna(ge[k]):
                est.append(float(ge[k]))
                break
    except Exception:
        pass
    try:
        rev = tk.financials.loc["Total Revenue"].dropna().sort_index()
        if len(rev) >= 3:
            est.append((rev.iloc[-1]/rev.iloc[0])**(1/(len(rev) - 1)) - 1)
    except Exception:
        pass
    if info.get("earningsGrowth") is not None:
        est.append(info["earningsGrowth"])
    return float(np.clip(np.median(est), 0.0, 0.25)) if est else np.nan


def fade_path(g, years=10, g_term=0.03):
    return [g + (g_term - g)*k/(years - 1) for k in range(years)]


def intrinsic_value(info, g, r=0.10, g_term=0.03, years=10):
    fcf, shares = info.get("freeCashflow"), info.get("sharesOutstanding")
    if not fcf or fcf <= 0 or not shares or g != g:
        return np.nan
    cash, pv = fcf, 0.0
    for k, gk in enumerate(fade_path(g, years, g_term), 1):
        cash *= 1 + gk
        pv += cash/(1 + r)**k
    return (pv + cash*(1 + g_term)/(r - g_term)/(1 + r)**years)/shares


def projection(price, g, iv, horizons=(1, 3, 5, 10)):
    # holds the valuation multiple constant, so projected price tracks projected earnings growth only
    cum = np.cumprod([1 + x for x in fade_path(g)])
    out = {f"price_{y}y": price*cum[y - 1] for y in horizons}
    out["cagr_10y"] = cum[-1]**(1/10) - 1
    out["years_to_double"] = math.log(2)/math.log(1 + g) if g > 0 else np.nan
    out["years_to_intrinsic"] = 0.0 if iv <= price else (math.log(iv/price)/math.log(1 + g) if g > 0 else np.nan)
    return out


INVEST_COLUMNS = ["quality", "proj_growth", "intrinsic_value", "margin_of_safety", "cagr_10y", "price_1y",
                  "price_3y", "price_5y", "price_10y", "years_to_double", "years_to_intrinsic"]


def scan():
    px = yf.download(UNIVERSE, period="5y", auto_adjust=True, progress=False)["Close"].dropna(how="all")
    trades, invest = [], []
    for t in UNIVERSE:
        if t not in px:
            continue
        c = px[t].dropna()
        if len(c) < 400:
            continue
        for name, pos in strategies(c).items():
            bt = backtest(c, pos)
            if (bt and bt["trades"] >= 8 and bt["profit_factor"] > 1 and active_signal(pos)
                    and (bt["oos_trades"] < 3 or bt["oos_win_rate"] >= 0.5)):
                trades.append({"ticker": t, "strategy": name, **bt})
        r252 = c.pct_change(252).dropna()
        ret = c.pct_change().dropna()
        invest.append({
            "ticker": t,
            "p_positive_1y": (r252 > 0).mean(),
            "cagr": (c.iloc[-1]/c.iloc[0])**(252/len(c)) - 1,
            "sharpe": ret.mean()/ret.std()*math.sqrt(252),
            "max_drawdown": (c/c.cummax() - 1).min(),
            "mom_12_1": c.iloc[-22]/c.iloc[-253] - 1 if len(c) > 253 else np.nan,
            "hurst": hurst(c),
            "cvar_5": var_cvar(ret.values)[1],
            "p_gain_mc_1y": gbm_monte_carlo(c)["p_gain"],
        })
    inv = pd.DataFrame(invest).set_index("ticker")
    for col in INVEST_COLUMNS:
        inv[col] = np.nan
    for t in inv.sort_values("mom_12_1", ascending=False).index[:15]:
        tk = yf.Ticker(t)
        try:
            i = tk.info or {}
        except Exception:
            i = {}
        inv.loc[t, "quality"] = sum([(i.get("returnOnEquity") or 0) > 0.15, (i.get("debtToEquity") or 999) < 100,
                                     (i.get("profitMargins") or 0) > 0.15, 0 < (i.get("trailingPE") or 999) < 25])
        g = growth_profile(tk, i)
        iv, price = intrinsic_value(i, g), px[t].dropna().iloc[-1]
        inv.loc[t, "proj_growth"] = g
        inv.loc[t, "intrinsic_value"] = iv
        if iv > 0:
            inv.loc[t, "margin_of_safety"] = (iv - price)/iv
        if g == g:
            for k, v in projection(price, g, iv).items():
                inv.loc[t, k] = v
    inv["score"] = (0.3*inv["p_positive_1y"] + 0.25*inv["quality"].fillna(0)/4 +
                    0.25*inv["mom_12_1"].rank(pct=True) +
                    0.2*inv["margin_of_safety"].fillna(0).clip(0, 1)).round(3)
    return pd.DataFrame(trades), inv.sort_values("score", ascending=False), px


def gamble_table():
    df = pd.DataFrame(GAMBLES, columns=["game", "bet", "p_win", "p_push", "ev_per_$1"])
    return df.sort_values("ev_per_$1", ascending=False)


def pairs_scan(px, entry=2.0):
    rows = []
    for a, b in PAIRS:
        if a not in px or b not in px:
            continue
        d = px[[a, b]].dropna()
        if len(d) < 400:
            continue
        y, x = np.log(d[a]), np.log(d[b])
        # full-sample hedge ratio leaks lookahead into the backtest; treat p_success as optimistic
        beta = np.polyfit(x, y, 1)[0]
        s = y - beta*x
        z = (s - s.rolling(60).mean())/s.rolling(60).std()
        rets, pos, s0 = [], 0, 0.0
        for t, zt in z.dropna().items():
            if pos == 0 and abs(zt) > entry:
                pos, s0 = -int(np.sign(zt)), s[t]
            elif (pos == -1 and zt <= 0) or (pos == 1 and zt >= 0):
                rets.append(pos*(s[t] - s0)/(1 + abs(beta)) - 4*COST)
                pos = 0
        n, zn, p, hl = len(rets), z.iloc[-1], coint(y, x)[1], ou_half_life(s)
        if n >= 8 and p < 0.05 and abs(zn) > entry and 2 <= hl <= 60:
            rows.append({"pair": f"{a}/{b}",
                         "action": f"long {a} / short {b}" if zn < 0 else f"short {a} / long {b}",
                         "z": zn, "coint_p": p, "half_life_days": hl, "trades": n,
                         "p_success": wilson_lower(sum(r > 0 for r in rets), n)})
    return pd.DataFrame(rows)


def dual_momentum():
    d = yf.download(["SPY", "EFA", "BIL", "AGG"], period="12y", auto_adjust=True, progress=False)["Close"].dropna()
    m = d.resample("ME").last()
    r12, nxt = m.pct_change(12).dropna(), m.pct_change().shift(-1)
    best, best_r = r12[["SPY", "EFA"]].idxmax(axis=1), r12[["SPY", "EFA"]].max(axis=1)
    pick = best.where(best_r > r12["BIL"], "AGG")
    hist = pd.Series([nxt.loc[t, p] for t, p in pick.items()], index=pick.index).dropna()
    r_now = d.iloc[-1]/d.iloc[-253] - 1
    top = r_now[["SPY", "EFA"]].idxmax()
    return {"hold": top if r_now[top] > r_now["BIL"] else "AGG",
            "returns_12m": {k: round(float(v), 4) for k, v in r_now.items()},
            "p_success_month": wilson_lower(int((hist > 0).sum()), len(hist))}


# ---------- sportsbook value bets ----------
def devig(prices):
    inv = {k: 1/v for k, v in prices.items()}
    s = sum(inv.values())
    return {k: v/s for k, v in inv.items()}


def odds_value_bets(min_ev=0.02):
    key = os.getenv("ODDS_API_KEY")
    if not key:
        return pd.DataFrame()
    import requests
    games = requests.get("https://api.the-odds-api.com/v4/sports/upcoming/odds",
                         params={"apiKey": key, "regions": "us,uk,eu", "markets": "h2h", "oddsFormat": "decimal"},
                         timeout=20).json()
    if not isinstance(games, list):
        return pd.DataFrame()
    rows = []
    for g in games:
        books = {b["key"]: {o["name"]: o["price"] for o in b["markets"][0]["outcomes"]}
                 for b in g["bookmakers"] if b["markets"]}
        if len(books) < 3:
            continue
        if "pinnacle" in books:
            probs = devig(books["pinnacle"])
        else:
            fair = [devig(v) for v in books.values()]
            probs = {k: np.mean([f[k] for f in fair if k in f]) for k in fair[0]}
        for name, p in probs.items():
            book, price = max(((b, o[name]) for b, o in books.items() if name in o), key=lambda x: x[1])
            ev = p*price - 1
            if ev >= min_ev:
                rows.append({"event": f'{g["home_team"]} v {g["away_team"]}', "pick": name, "book": book,
                             "odds": price, "p_win": p, "ev_per_$1": ev, "quarter_kelly": kelly(price, p)/4})
    return pd.DataFrame(rows).sort_values("ev_per_$1", ascending=False) if rows else pd.DataFrame()


# ---------- empirical pattern study ----------
def pattern_study(symbol="^GSPC", start="1950-01-01"):
    c = yf.download(symbol, start=start, auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    ret = c.pct_change().dropna()
    monthly = c.resample("ME").last().pct_change().dropna()

    def calendar_table(r, key, n_tests):
        g = r.groupby(key)
        t = pd.DataFrame({"mean": g.mean(), "win_rate": g.apply(lambda x: (x > 0).mean()), "n": g.size(),
                          "p_value": g.apply(lambda x: ttest_1samp(x, 0).pvalue)})
        t["p_bonferroni"] = (t["p_value"]*n_tests).clip(upper=1)
        return {str(k): v for k, v in t.round(4).to_dict("index").items()}

    dd = c/c.cummax() - 1
    episodes = [{"peak": str(g.index[0].date()), "trough": str(g.idxmin().date()), "depth": round(float(g.min()), 3),
                 "days_to_trough": (g.idxmin() - g.index[0]).days,
                 "days_peak_to_recovery": (g.index[-1] - g.index[0]).days,
                 "recovered": bool(g.index[-1] != dd.index[-1])}
                for _, g in dd.groupby((dd == 0).cumsum()) if g.min() <= -0.2]
    fwd_1y = c.shift(-252)/c - 1
    after = fwd_1y[(dd <= -0.10) & (dd.shift(1) > -0.10)].dropna()
    ma = c.rolling(200).mean()
    ok = ma.notna()
    fwd_21 = c.pct_change(21).shift(-21)[ok]
    above = (c > ma)[ok]
    return {
        "symbol": symbol, "years": round(len(c)/252, 1),
        "by_month": calendar_table(monthly, monthly.index.month, 12),
        "by_weekday": calendar_table(ret, ret.index.dayofweek, 5),
        "drawdown_episodes_20pct": episodes,
        "after_10pct_pullback_1y": {"n": len(after), "p_positive": float((after > 0).mean()),
                                    "median": float(after.median()),
                                    "unconditional_p_positive": float((fwd_1y.dropna() > 0).mean())},
        "autocorr": {"ret_lag1": float(ret.autocorr(1)), "sq_ret_lag1": float((ret**2).autocorr(1)),
                     "abs_ret_lag1": float(ret.abs().autocorr(1))},
        "fwd_21d_mean": {"above_200sma": float(fwd_21[above].mean()), "below_200sma": float(fwd_21[~above].mean())},
    }


def martingale_sim(bankroll=1000, base=10, spins=1000, n=5000, p=18/37, seed=0):
    rng = np.random.default_rng(seed)
    bank, bet = np.full(n, float(bankroll)), np.full(n, float(base))
    for _ in range(spins):
        win = rng.random(n) < p
        stake = np.minimum(bet, bank)
        bank = bank + np.where(win, stake, -stake)
        bet = np.where(win, base, bet*2)
    return {"p_ruin": float((bank <= 0).mean()), "p_profit": float((bank > bankroll).mean()),
            "mean_final": float(bank.mean()), "p5_final": float(np.quantile(bank, .05))}


# ---------- study module ----------
def slug(text):
    return re.sub(r"\W+", "_", text.lower()).strip("_")


def fetch_wiki(title):
    import requests
    r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" + title.replace(" ", "_"),
                     headers={"User-Agent": "trading-agent"}, timeout=15)
    return r.json().get("extract", "") if r.ok else ""


def fetch_arxiv(query, n=3):
    import requests
    r = requests.get("http://export.arxiv.org/api/query", timeout=20,
                     params={"search_query": f'all:"{query}"', "max_results": n, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    return [(e.findtext("a:title", namespaces=ns).strip(), e.findtext("a:summary", namespaces=ns).strip())
            for e in ET.fromstring(r.text).findall("a:entry", ns)]


def study(force=False):
    os.makedirs("notes", exist_ok=True)

    def write_note(path, system, content, max_tokens=800):
        if force or not os.path.exists(path):
            open(path, "w", encoding="utf-8").write(llm(system, content, max_tokens))

    def synthesize(prefix, out, instruction):
        paths = glob.glob(f"notes/{prefix}_*.md")
        if paths:
            write_note(out, instruction, "\n\n".join(open(p, encoding="utf-8").read() for p in paths), 1500)

    for kind, titles in {"concepts": TOPICS, "history": HISTORY, "figures": FIGURES}.items():
        for title in titles:
            src = fetch_wiki(title)
            if src:
                write_note(f"notes/{kind}_{slug(title)}.md", PROMPTS[kind], f"Topic: {title}\nSource:\n{src}")
    for q in ARXIV_QUERIES:
        papers = "\n\n".join(f"{t}\n{a}" for t, a in fetch_arxiv(q))
        write_note(f"notes/papers_{slug(q)}.md",
                   "Summarize key findings, methods and stated limitations per paper. Use only the abstracts.", papers)
    synthesize("figures", "notes/synth_habits.md",
               "List habits and practices shared by multiple figures, naming only figures whose notes state them. "
               "Separate documented habits from stated beliefs. End with the survivorship-bias caveat.")
    synthesize("history", "notes/synth_cycles.md",
               "Extract recurring patterns across the episodes: preconditions, triggers, durations, aftermath. "
               "Name the episodes supporting each pattern. Use only the notes.")


def load_notes(limit=8000):
    paths = sorted(glob.glob("notes/*.md"), key=lambda p: not os.path.basename(p).startswith("synth_"))
    return "\n\n".join(open(p, encoding="utf-8").read() for p in paths)[:limit]


def ask(question):
    paths = glob.glob("notes/*.md")
    if not paths:
        return "No notes found. Run: python agent.py study"
    words = question.lower().split()
    paths = sorted(paths, key=lambda p: -sum(w in open(p, encoding="utf-8").read().lower() for w in words))[:4]
    ctx = "\n\n".join(open(p, encoding="utf-8").read() for p in paths)
    return llm("Answer from the notes. State explicitly when the notes do not cover something.",
               f"Notes:\n{ctx}\n\nQuestion: {question}", 800)


# ---------- paper-trading bot ----------
class PaperBot:
    def __init__(self, cash=10_000, max_positions=5, max_dd=0.15, slip=0.0005, hold_days=20, path="bot_state.json"):
        self.path, self.max_positions, self.max_dd = path, max_positions, max_dd
        self.slip, self.hold_days = slip, hold_days
        s = json.load(open(path)) if os.path.exists(path) else {}
        self.cash, self.pos, self.peak = s.get("cash", cash), s.get("pos", {}), s.get("peak", cash)
        self.halted, self.trades = s.get("halted", False), s.get("trades", [])

    def equity(self, last):
        return self.cash + sum(p["shares"]*last[t] for t, p in self.pos.items())

    def _sell(self, ticker, price):
        p = self.pos.pop(ticker)
        fill = price*(1 - self.slip)
        self.cash += p["shares"]*fill
        self.trades.append({"ticker": ticker, "ret": float(fill/p["entry"] - 1)})

    def step(self, signals, last, atrs):
        equity = float(self.equity(last))
        self.peak = max(self.peak, equity)
        # kill switch persists across runs until bot_state.json is deleted
        self.halted = self.halted or equity < self.peak*(1 - self.max_dd)
        for t, p in list(self.pos.items()):
            p["age"] += 1
            if self.halted or last[t] <= p["stop"] or p["age"] >= self.hold_days:
                self._sell(t, last[t])
        if not self.halted:
            for t in signals:
                if t in self.pos or len(self.pos) >= self.max_positions or not (atrs[t] > 0 and last[t] > 0):
                    continue
                fill = float(last[t]*(1 + self.slip))
                sizing = position_size(equity, float(last[t]), float(atrs[t]))
                shares = min(sizing["shares"], int(self.cash//fill))
                if shares > 0:
                    self.cash -= shares*fill
                    self.pos[t] = {"shares": shares, "entry": fill, "stop": sizing["stop"], "age": 0}
        json.dump({"cash": float(self.cash), "pos": self.pos, "peak": float(self.peak), "halted": bool(self.halted),
                   "trades": self.trades}, open(self.path, "w"))
        return {"equity": round(equity, 2), "cash": round(float(self.cash), 2), "positions": self.pos,
                "halted": bool(self.halted), "closed_trades": len(self.trades)}


def run_bot():
    trades, _, px = scan()
    last = px.iloc[-1]
    close_only_atr = px.diff().abs().rolling(14).mean().iloc[-1]
    ranked = trades.sort_values("p_success", ascending=False)["ticker"].unique().tolist() if len(trades) else []
    print(PaperBot().step(ranked, last, close_only_atr))


# ---------- report ----------
def report(trades, inv, gam, extra):
    if not has_llm():
        return ""
    data = {"gambles": gam.head(6).to_dict("records"),
            "trades": trades.head(10).to_dict("records") if len(trades) else [],
            "invest": inv.head(10).reset_index().to_dict("records"), "extra": extra, "notes": load_notes()}
    return llm("Summarize ranked lists using only numbers in the data. Never invent or adjust probabilities. "
               "Explain each method using data['notes']. "
               "State every percentage is historical, not a forecast, and that gambling has negative expected value.",
               json.dumps(data, default=float), 1500)


def full_scan():
    pd.options.display.float_format = "{:.3f}".format
    trades, inv, px = scan()
    gam, pairs, dual, vb = gamble_table(), pairs_scan(px), dual_momentum(), odds_value_bets()
    print("\n=== GAMBLES (ranked by lowest house edge) ===\n", gam.to_string(index=False))
    print("\n=== SPORTSBOOK VALUE BETS (+EV vs de-vigged consensus) ===\n",
          vb.head(10).to_string(index=False) if len(vb) else "none (set ODDS_API_KEY or no edge found)")
    print("\n=== TRADES (active signals, p_success = Wilson lower bound of backtest win rate) ===")
    print(trades.sort_values("p_success", ascending=False).to_string(index=False) if len(trades) else "none")
    print("\n=== PAIRS (active, cointegrated) ===\n", pairs.to_string(index=False) if len(pairs) else "none")
    print("\n=== DUAL MOMENTUM ===\n", dual)
    cols = ["score", "p_positive_1y", "proj_growth", "intrinsic_value", "margin_of_safety", "cagr_10y",
            "price_1y", "price_3y", "price_5y", "price_10y", "years_to_double", "years_to_intrinsic"]
    print("\n=== INVEST (projected growth, intrinsic value, time horizons) ===\n",
          inv.head(10).reindex(columns=cols).to_string())
    extra = {"pairs": pairs.to_dict("records"), "dual_momentum": dual, "value_bets": vb.head(5).to_dict("records"),
             "patterns": pattern_study(), "martingale": martingale_sim()}
    print("\n" + report(trades, inv, gam, extra))
    print("\n" + DISCLAIMER)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "scan"
    if cmd == "bet" and len(argv) == 4:
        print(value_bet(float(argv[2]), float(argv[3])))
    elif cmd == "size" and len(argv) == 4:
        d = yf.download(argv[2], period="6mo", auto_adjust=True, progress=False)
        d.columns = d.columns.get_level_values(0)
        print(position_size(float(argv[3]), float(d.Close.iloc[-1]), float(atr(d))))
    elif cmd == "study":
        study(force="--force" in argv)
    elif cmd == "ask":
        print(ask(" ".join(argv[2:])))
    elif cmd == "bot":
        run_bot()
    elif cmd == "patterns":
        print(json.dumps({"market": pattern_study(), "martingale": martingale_sim()}, indent=1, default=float))
    else:
        full_scan()


if __name__ == "__main__":
    main(sys.argv)
