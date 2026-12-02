import os

import pandas as pd
import streamlit as st

for key in ("ANTHROPIC_API_KEY", "ODDS_API_KEY"):
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

import agent  # noqa: E402

st.set_page_config(page_title="Research Agent", layout="wide")
st.title("Trading & Gambling Research Agent")
st.caption(agent.DISCLAIMER)


@st.cache_data(ttl=3600, show_spinner="Scanning markets (2 to 5 minutes)…")
def run_scan():
    trades, inv, px = agent.scan()
    return trades, inv, agent.pairs_scan(px), agent.dual_momentum(), agent.odds_value_bets()


def pct(df, cols):
    out = df.copy()
    for c in cols:
        if c in out:
            out[c] = (out[c]*100).round(1)
    return out


scan_tab, gamble_tab, study_tab, pattern_tab = st.tabs(["Live scan", "Gambles", "Study room", "Patterns"])

with scan_tab:
    if st.button("Run live scan", type="primary"):
        st.session_state["scan"] = run_scan()
    if "scan" in st.session_state:
        trades, inv, pairs, dual, value_bets = st.session_state["scan"]
        st.subheader("Trades to perform (active signals)")
        if len(trades):
            st.dataframe(pct(trades.sort_values("p_success", ascending=False),
                             ["win_rate", "p_success", "p_bayes_5pct", "oos_win_rate", "avg_return"]),
                         hide_index=True)
            st.caption("p_success = Wilson 95% lower bound of backtest win rate, in %.")
        else:
            st.info("No active signals passed the filters today.")
        st.subheader("Companies to invest in")
        cols = ["score", "p_positive_1y", "proj_growth", "intrinsic_value", "margin_of_safety", "cagr_10y",
                "price_1y", "price_3y", "price_5y", "price_10y", "years_to_double", "years_to_intrinsic"]
        st.dataframe(inv.head(10).reindex(columns=cols).round(3))
        st.subheader("Pairs trades")
        if len(pairs):
            st.dataframe(pairs.round(3), hide_index=True)
        else:
            st.info("None active.")
        st.subheader("Dual momentum")
        st.json(dual)
        st.subheader("Sportsbook value bets")
        if len(value_bets):
            st.dataframe(value_bets.round(3), hide_index=True)
        else:
            st.info("None found, or no ODDS_API_KEY set.")
        if st.button("Write AI summary"):
            if os.getenv("ANTHROPIC_API_KEY"):
                with st.spinner("Writing…"):
                    st.write(agent.report(trades, inv, agent.gamble_table(),
                                          {"pairs": pairs.to_dict("records"), "dual_momentum": dual,
                                           "value_bets": value_bets.head(5).to_dict("records")}))
            else:
                st.warning("Add ANTHROPIC_API_KEY in the app’s Secrets.")

with gamble_tab:
    st.dataframe(agent.gamble_table(), hide_index=True)

with study_tab:
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("Add ANTHROPIC_API_KEY in the app’s Secrets to use the study room.")
    else:
        if st.button("Build study notes (about 5 minutes)"):
            with st.spinner("Studying Wikipedia and arXiv…"):
                agent.study()
            st.success("Notes ready.")
        question = st.text_input("Ask about the math, strategies, bots, history or habits of successful figures")
        if question:
            st.write(agent.ask(question))

with pattern_tab:
    if st.button("Run pattern study"):
        with st.spinner("Analysing 75 years of S&P 500 data…"):
            st.session_state["patterns"] = (agent.pattern_study(), agent.martingale_sim())
    if "patterns" in st.session_state:
        market, martingale = st.session_state["patterns"]
        st.subheader("Martingale on roulette")
        st.json(martingale)
        st.subheader("Month-of-year effect")
        st.dataframe(pd.DataFrame(market["by_month"]).T)
        st.subheader("Day-of-week effect")
        st.dataframe(pd.DataFrame(market["by_weekday"]).T)
        st.subheader("Drawdowns of 20% or more")
        st.dataframe(pd.DataFrame(market["drawdown_episodes_20pct"]), hide_index=True)
        st.json({k: market[k] for k in ("after_10pct_pullback_1y", "autocorr", "fwd_21d_mean")})
