import os
import re

import pandas as pd
import streamlit as st

for key in ("ANTHROPIC_API_KEY", "ODDS_API_KEY"):
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

import agent  # noqa: E402

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "GOOGL": "Alphabet (Google)", "AMZN": "Amazon",
         "META": "Meta (Facebook)", "TSLA": "Tesla", "AVGO": "Broadcom", "JPM": "JPMorgan Chase", "V": "Visa",
         "MA": "Mastercard", "UNH": "UnitedHealth", "LLY": "Eli Lilly", "COST": "Costco", "WMT": "Walmart",
         "HD": "Home Depot", "PG": "Procter & Gamble", "KO": "Coca-Cola", "PEP": "PepsiCo", "XOM": "ExxonMobil",
         "CVX": "Chevron", "ORCL": "Oracle", "NFLX": "Netflix", "AMD": "AMD", "CRM": "Salesforce", "ADBE": "Adobe",
         "BRK-B": "Berkshire Hathaway", "JNJ": "Johnson & Johnson", "ABBV": "AbbVie", "MRK": "Merck"}
STRATEGY = {"Trend (50/200 SMA cross)": ("Trend following", "Short-term price trend moved above the long-term trend"),
            "Mean reversion (RSI2, Connors)": ("Buy the dip", "Price fell sharply while the long-term trend is up"),
            "Breakout (Donchian 55/20, Turtles)": ("Breakout", "Price reached a new high"),
            "Momentum (12-1, Jegadeesh-Titman)": ("Momentum", "Strong gain over the past 12 months")}
FUNDS = {"SPY": "US stocks", "EFA": "Stocks outside the US", "AGG": "US bonds"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def name(ticker):
    return f"{NAMES.get(ticker, ticker)} ({ticker})"


def pc(x, digits=0):
    return (x*100).round(digits)


def plain_pair(action):
    first, x, y = re.match(r"(long|short) (\S+) / (?:long|short) (\S+)", action).groups()
    buy, sell = (x, y) if first == "long" else (y, x)
    return f"Buy {name(buy)} and bet against {name(sell)}"


@st.cache_data(ttl=3600, show_spinner="Scanning markets. This takes 2 to 5 minutes…")
def run_scan():
    trades, inv, px = agent.scan()
    return (trades, inv, agent.pairs_scan(px), agent.dual_momentum(), agent.odds_value_bets(),
            px.iloc[-1].to_dict())


st.title("Trading & Gambling Research Agent")
scan_tab, gamble_tab, study_tab, pattern_tab = st.tabs(["Live scan", "Gambles", "Study room", "Patterns"])

with scan_tab:
    if st.button("Run live scan", type="primary"):
        st.session_state["scan"] = run_scan()
    if "scan" in st.session_state:
        trades, inv, pairs, dual, value_bets, prices = st.session_state["scan"]

        st.subheader("Trades to make now")
        if len(trades):
            t = trades.sort_values("p_success", ascending=False)
            st.dataframe(pd.DataFrame({
                "Company": t["ticker"].map(name),
                "Strategy": t["strategy"].map(lambda s: STRATEGY[s][0]),
                "Why": t["strategy"].map(lambda s: STRATEGY[s][1]),
                "Past trades": t["trades"],
                "Past win rate (%)": pc(t["win_rate"]),
                "Chance of success (%)": pc(t["p_success"]),
                "Average profit per trade (%)": pc(t["avg_return"], 1),
            }), hide_index=True)
        else:
            st.write("None right now.")

        st.subheader("Companies to invest in")
        top = inv.head(10)
        tickers = top.index.to_series()
        st.dataframe(pd.DataFrame({
            "Company": tickers.map(name),
            "Price now ($)": tickers.map(prices).round(2),
            "Chance of a gain after 1 year (%)": pc(top["p_positive_1y"]),
            "Expected yearly growth (%)": pc(top["proj_growth"], 1),
            "Estimated fair price ($)": top["intrinsic_value"].round(2),
            "Discount to fair price (%)": pc(top["margin_of_safety"]),
            "Projected price in 1 year ($)": top["price_1y"].round(2),
            "Projected price in 3 years ($)": top["price_3y"].round(2),
            "Projected price in 5 years ($)": top["price_5y"].round(2),
            "Projected price in 10 years ($)": top["price_10y"].round(2),
            "Years for price to double": top["years_to_double"].round(1),
        }), hide_index=True)

        st.subheader("Pairs trades")
        if len(pairs):
            st.dataframe(pd.DataFrame({
                "What to do": pairs["action"].map(plain_pair),
                "Chance of success (%)": pc(pairs["p_success"]),
                "Past trades": pairs["trades"],
            }), hide_index=True)
        else:
            st.write("None right now.")

        st.subheader("Where to put money now")
        left, right = st.columns(2)
        left.metric("Best choice", FUNDS[dual["hold"]])
        right.metric("Chance of success each month (%)", int(round(dual["p_success_month"]*100)))

        st.subheader("Sportsbook bets with an edge")
        if len(value_bets):
            st.dataframe(pd.DataFrame({
                "Match": value_bets["event"], "Bet on": value_bets["pick"], "Bookmaker": value_bets["book"],
                "Odds": value_bets["odds"].round(2), "Chance of winning (%)": pc(value_bets["p_win"]),
                "Expected profit per $100 bet ($)": (value_bets["ev_per_$1"]*100).round(1),
                "Suggested stake (% of your money)": pc(value_bets["quarter_kelly"], 1),
            }), hide_index=True)
        else:
            st.write("None right now.")

        if st.button("Write a summary"):
            if os.getenv("ANTHROPIC_API_KEY"):
                with st.spinner("Writing…"):
                    st.write(agent.report(trades, inv, agent.gamble_table(),
                                          {"pairs": pairs.to_dict("records"), "dual_momentum": dual,
                                           "value_bets": value_bets.head(5).to_dict("records")}))
            else:
                st.warning("Add ANTHROPIC_API_KEY in the app’s Secrets.")

with gamble_tab:
    g = agent.gamble_table()
    st.dataframe(pd.DataFrame({
        "Game": g["game"], "Bet": g["bet"],
        "Chance of winning (%)": (g["p_win"]*100).round(2),
        "Expected loss per $100 bet ($)": (-g["ev_per_$1"]*100).round(2),
    }), hide_index=True)

with study_tab:
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("Add ANTHROPIC_API_KEY in the app’s Secrets to use the study room.")
    else:
        if st.button("Build study notes (about 5 minutes)"):
            with st.spinner("Studying…"):
                agent.study()
            st.success("Notes ready.")
        question = st.text_input("Ask a question")
        if question:
            st.write(agent.ask(question))

with pattern_tab:
    if st.button("Run pattern study"):
        with st.spinner("Analysing 75 years of S&P 500 data…"):
            st.session_state["patterns"] = (agent.pattern_study(), agent.martingale_sim())
    if "patterns" in st.session_state:
        market, martingale = st.session_state["patterns"]

        st.subheader("Doubling your bet after every loss on roulette")
        a, b, c = st.columns(3)
        a.metric("Players who lost everything (%)", int(round(martingale["p_ruin"]*100)))
        b.metric("Players who ended in profit (%)", int(round(martingale["p_profit"]*100)))
        c.metric("Average ending money ($)", int(round(martingale["mean_final"])))

        st.subheader("US stock market after a 10% fall")
        a, b = st.columns(2)
        a.metric("Higher 1 year later (%)", int(round(market["after_10pct_pullback_1y"]["p_positive"]*100)))
        b.metric("Higher after any 1 year (%)",
                 int(round(market["after_10pct_pullback_1y"]["unconditional_p_positive"]*100)))

        st.subheader("Average return by month")
        st.dataframe(pd.DataFrame([
            {"Month": MONTHS[int(k) - 1], "Average return (%)": round(v["mean"]*100, 2),
             "Years it rose (%)": round(v["win_rate"]*100)} for k, v in market["by_month"].items()
        ]), hide_index=True)

        st.subheader("Average return by weekday")
        st.dataframe(pd.DataFrame([
            {"Day": DAYS[int(k)], "Average return (%)": round(v["mean"]*100, 3),
             "Days it rose (%)": round(v["win_rate"]*100)} for k, v in market["by_weekday"].items()
        ]), hide_index=True)

        st.subheader("Big falls of 20% or more")
        st.dataframe(pd.DataFrame([
            {"Market peak": e["peak"], "Market bottom": e["trough"], "Fall (%)": round(e["depth"]*100),
             "Days to bottom": e["days_to_trough"], "Days to recover": e["days_peak_to_recovery"],
             "Recovered": "Yes" if e["recovered"] else "Not yet"} for e in market["drawdown_episodes_20pct"]
        ]), hide_index=True)
