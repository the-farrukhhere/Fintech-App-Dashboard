import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize
import streamlit as st
import yfinance as yf


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ApexQuant AI | Robo-Advisor & Portfolio Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-banner h1 {
        color: #ffffff;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-banner p {
        color: #cbd5e1;
        margin: 0;
        font-size: 0.95rem;
    }
    .disclaimer-box {
        background-color: #fffbeb;
        border-left: 4px solid #d97706;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        color: #78350f;
        font-size: 0.86rem;
        margin-top: 0.75rem;
    }
    .rec-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Universe & Profile Constants
# ---------------------------------------------------------------------------
ASSET_UNIVERSE: Dict[str, Dict[str, str]] = {
    "SPY": {"name": "US Large Cap Equities (S&P 500)", "class": "US Equity"},
    "QQQ": {"name": "US Growth / Tech Equities (Nasdaq-100)", "class": "US Equity"},
    "IWM": {"name": "US Small Cap Equities (Russell 2000)", "class": "US Equity"},
    "VEA": {"name": "Developed International Equities", "class": "Intl Equity"},
    "VWO": {"name": "Emerging Markets Equities", "class": "Intl Equity"},
    "AGG": {"name": "US Aggregate Investment-Grade Bonds", "class": "Fixed Income"},
    "IEF": {"name": "7-10 Year US Treasury Bonds", "class": "Fixed Income"},
    "TLT": {"name": "20+ Year US Treasury Bonds", "class": "Fixed Income"},
    "GLD": {"name": "Gold Bullion", "class": "Alternatives"},
    "VNQ": {"name": "US Real Estate (REITs)", "class": "Alternatives"},
}

BENCHMARKS: Dict[str, str] = {
    "SPY": "S&P 500 ETF (US Large Cap)",
    "AGG": "US Aggregate Bond ETF",
    "VT": "Global Total Stock Market ETF",
}

RISK_PROFILES: Dict[str, Dict] = {
    "Conservative": {
        "score_range": (0, 24),
        "target_equity": 0.25,
        "target_bonds": 0.60,
        "target_alts": 0.15,
        "max_single_weight": 0.35,
        "risk_aversion": 8.0,
        "summary": "Prioritizes capital preservation and steady income with tightly capped equity drawdowns.",
        "strategy_notes": [
            "Anchors portfolio in investment-grade and Treasury fixed income for ballast.",
            "Uses a modest core of large-cap and international equities for inflation defense.",
            "Includes gold/real assets to cushion rate or inflation surprises.",
        ],
    },
    "Moderate Conservative": {
        "score_range": (25, 42),
        "target_equity": 0.40,
        "target_bonds": 0.45,
        "target_alts": 0.15,
        "max_single_weight": 0.35,
        "risk_aversion": 5.5,
        "summary": "Balances income stability with measured growth over medium-term horizons.",
        "strategy_notes": [
            "Splits core exposure across defensive US/international stocks and intermediate bonds.",
            "Limits high-beta growth tilt to reduce sequence-of-returns risk.",
            "Maintains disciplined rebalancing bands to harvest volatility.",
        ],
    },
    "Balanced": {
        "score_range": (43, 62),
        "target_equity": 0.60,
        "target_bonds": 0.25,
        "target_alts": 0.15,
        "max_single_weight": 0.35,
        "risk_aversion": 3.5,
        "summary": "Seeks balanced long-term capital appreciation alongside bond and real-asset diversification.",
        "strategy_notes": [
            "Combines broad US and global equities with core fixed income and alternatives.",
            "Captures compound growth while dampening severe equity bear markets.",
            "Suited for multi-year goals with moderate tolerance for interim fluctuations.",
        ],
    },
    "Growth": {
        "score_range": (63, 80),
        "target_equity": 0.75,
        "target_bonds": 0.15,
        "target_alts": 0.10,
        "max_single_weight": 0.40,
        "risk_aversion": 2.2,
        "summary": "Emphasizes multi-year wealth accumulation and accepts substantial interim volatility.",
        "strategy_notes": [
            "Overweights US large-cap, growth, and international equities for compounding.",
            "Keeps a targeted fixed-income sleeve to aid opportunistic rebalancing.",
            "Designed for horizons typically 7+ years where short-term dips can be ridden out.",
        ],
    },
    "Aggressive Growth": {
        "score_range": (81, 100),
        "target_equity": 0.90,
        "target_bonds": 0.00,
        "target_alts": 0.10,
        "max_single_weight": 0.45,
        "risk_aversion": 1.3,
        "summary": "Maximizes long-term compounding potential and tolerates deep drawdowns along the way.",
        "strategy_notes": [
            "Concentrates capital across US growth, broad equities, small caps, and global markets.",
            "Accepts sharp cyclical drawdowns in pursuit of higher long-run expected returns.",
            "Best suited for long horizons (10+ years) and strong emotional drawdown resilience.",
        ],
    },
}


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "profile_completed": False,
        "investor_name": "Alex Morgan",
        "financial_goal": "Long-Term Wealth & Retirement",
        "investment_objective": "Balanced Growth",
        "investment_amount": 100000.0,
        "monthly_contribution": 1000.0,
        "time_horizon_years": 10,
        "q_drawdown": "Hold steady and look for rebalancing opportunities",
        "q_experience": "Intermediate (ETFs, index funds, basic risk metrics)",
        "q_liquidity": "More than 5 years before I need most of this capital",
        "q_income_stability": "High / Steady salary or diversified income streams",
        "custom_weights": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# Investor Profiling & AI Recommendation Engine
# ---------------------------------------------------------------------------
def calculate_risk_score(
    q_drawdown: str,
    q_experience: str,
    q_liquidity: str,
    q_income_stability: str,
    time_horizon_years: int,
    investment_objective: str,
) -> Tuple[int, str]:
    drawdown_map = {
        "Sell immediately to prevent further losses": 5,
        "Feel anxious and reduce exposure": 12,
        "Hold steady and look for rebalancing opportunities": 22,
        "Buy more aggressively at lower prices": 30,
    }
    exp_map = {
        "Beginner (New to investing)": 5,
        "Intermediate (ETFs, index funds, basic risk metrics)": 13,
        "Experienced (Comfortable with volatility and asset allocation)": 20,
    }
    liq_map = {
        "Within 1-2 years": 4,
        "3-5 years": 11,
        "More than 5 years before I need most of this capital": 20,
    }
    inc_map = {
        "Variable / Uncertain": 5,
        "Moderate / Transitioning": 10,
        "High / Steady salary or diversified income streams": 15,
    }
    obj_map = {
        "Capital Preservation": 2,
        "Steady Income": 5,
        "Balanced Growth": 9,
        "Aggressive Capital Appreciation": 15,
    }

    horizon_pts = int(np.clip((time_horizon_years - 1) * (15.0 / 29.0), 0, 15))
    raw_score = (
        drawdown_map.get(q_drawdown, 15)
        + exp_map.get(q_experience, 12)
        + liq_map.get(q_liquidity, 12)
        + inc_map.get(q_income_stability, 10)
        + horizon_pts
        + obj_map.get(investment_objective, 8)
    )
    score = int(np.clip(round(raw_score), 0, 100))

    profile_name = "Balanced"
    for name, cfg in RISK_PROFILES.items():
        low, high = cfg["score_range"]
        if low <= score <= high:
            profile_name = name
            break

    return score, profile_name


def generate_ai_allocation(
    tickers: List[str],
    profile_name: str,
    risk_score: int,
    time_horizon_years: int,
    investment_objective: str,
) -> Tuple[Dict[str, float], List[str]]:
    """
    Generates an AI-style personalized asset allocation combining profile targets,
    horizon/objective adjustments, and risk-adjusted asset tilts.
    """
    cfg = RISK_PROFILES[profile_name]
    eq_target = cfg["target_equity"]
    bd_target = cfg["target_bonds"]
    alt_target = cfg["target_alts"]

    # Adjust slightly for horizon and objective
    if time_horizon_years <= 3:
        eq_target -= 0.10
        bd_target += 0.10
    elif time_horizon_years >= 15:
        eq_target += 0.05
        bd_target -= 0.05

    if investment_objective == "Steady Income":
        bd_target += 0.08
        eq_target -= 0.08
    elif investment_objective == "Aggressive Capital Appreciation":
        eq_target += 0.07
        bd_target -= 0.07

    # Normalize class targets
    eq_target = float(np.clip(eq_target, 0.10, 0.95))
    bd_target = float(np.clip(bd_target, 0.0, 0.80))
    alt_target = float(np.clip(alt_target, 0.0, 0.30))
    total_class = eq_target + bd_target + alt_target
    eq_target /= total_class
    bd_target /= total_class
    alt_target /= total_class

    # Group selected tickers by asset class
    class_tickers: Dict[str, List[str]] = {
        "US Equity": [],
        "Intl Equity": [],
        "Fixed Income": [],
        "Alternatives": [],
    }
    for t in tickers:
        a_class = ASSET_UNIVERSE.get(t, {}).get("class", "US Equity")
        class_tickers.setdefault(a_class, []).append(t)

    # Tilt weights within classes based on risk score
    tilt_growth = (risk_score - 50.0) / 100.0  # -0.5 to +0.5
    raw_weights: Dict[str, float] = {t: 0.0 for t in tickers}

    # Equity split across US Equity and Intl Equity
    eq_list = class_tickers["US Equity"] + class_tickers["Intl Equity"]
    if eq_list and eq_target > 0:
        us_list = class_tickers["US Equity"]
        intl_list = class_tickers["Intl Equity"]
        us_share = 0.72 if (us_list and intl_list) else (1.0 if us_list else 0.0)
        intl_share = 1.0 - us_share

        if us_list:
            us_raw = {}
            for t in us_list:
                if t == "QQQ":
                    us_raw[t] = max(0.15, 0.30 + 0.35 * tilt_growth)
                elif t == "IWM":
                    us_raw[t] = max(0.10, 0.20 + 0.25 * tilt_growth)
                else:
                    us_raw[t] = max(0.25, 0.50 - 0.20 * tilt_growth)
            s_us = sum(us_raw.values())
            for t, val in us_raw.items():
                raw_weights[t] += eq_target * us_share * (val / s_us)

        if intl_list:
            intl_raw = {}
            for t in intl_list:
                if t == "VWO":
                    intl_raw[t] = max(0.20, 0.40 + 0.35 * tilt_growth)
                else:
                    intl_raw[t] = max(0.30, 0.60 - 0.35 * tilt_growth)
            s_intl = sum(intl_raw.values())
            for t, val in intl_raw.items():
                raw_weights[t] += eq_target * intl_share * (val / s_intl)

    # Bond split
    bd_list = class_tickers["Fixed Income"]
    if bd_list and bd_target > 0:
        bd_raw = {}
        for t in bd_list:
            if t == "TLT":
                bd_raw[t] = max(0.10, 0.25 + 0.20 * tilt_growth)
            elif t == "IEF":
                bd_raw[t] = 0.35
            else:
                bd_raw[t] = max(0.25, 0.45 - 0.20 * tilt_growth)
        s_bd = sum(bd_raw.values())
        for t, val in bd_raw.items():
            raw_weights[t] += bd_target * (val / s_bd)

    # Alternatives split
    alt_list = class_tickers["Alternatives"]
    if alt_list and alt_target > 0:
        for t in alt_list:
            raw_weights[t] += alt_target / len(alt_list)

    # If a major asset class had no selected tickers, redistribute evenly across active tickers
    assigned = sum(raw_weights.values())
    if assigned <= 1e-9:
        even_w = 1.0 / len(tickers)
        weights = {t: even_w for t in tickers}
    else:
        weights = {t: w / assigned for t, w in raw_weights.items()}

    # Cap single-position concentration at 45% and re-normalize
    max_cap = 0.45
    for _ in range(10):
        over = {t: w for t, w in weights.items() if w > max_cap}
        if not over:
            break
        excess = sum(w - max_cap for w in over.values())
        for t in over:
            weights[t] = max_cap
        under_keys = [t for t, w in weights.items() if w < max_cap - 1e-9]
        if not under_keys:
            break
        under_sum = sum(weights[t] for t in under_keys)
        for t in under_keys:
            share = (weights[t] / under_sum) if under_sum > 0 else (1.0 / len(under_keys))
            weights[t] += excess * share

    total_w = sum(weights.values())
    weights = {t: round(w / total_w, 6) for t, w in weights.items()}
    # Fix rounding residual on largest holding
    diff = round(1.0 - sum(weights.values()), 6)
    top_ticker = max(weights, key=weights.get)
    weights[top_ticker] = round(weights[top_ticker] + diff, 6)

    rationale = [
        f"Assigned **${profile_name}** profile (Risk Score: **{risk_score}/100**) for a **{time_horizon_years}-year** horizon and **{investment_objective}** objective.",
        f"Calibrated strategic class mix to roughly **{eq_target*100:.0f}% Equities / {bd_target*100:.0f}% Fixed Income / {alt_target*100:.0f}% Alternatives** (subject to selected universe).",
        "Applied a **45% single-asset concentration ceiling** to avoid unintended single-ETF overexposure.",
    ]
    return weights, rationale


# ---------------------------------------------------------------------------
# Market Data Retrieval & Deterministic Fallback Engine
# ---------------------------------------------------------------------------
def generate_fallback_prices(
    tickers: List[str], start_date: pd.Timestamp, end_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Generates realistic, deterministic correlated daily price series when live
    market data is unavailable or rate-limited.
    """
    dates = pd.bdate_range(start=start_date, end=end_date)
    if len(dates) < 30:
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=756)

    n_days = len(dates)
    n_assets = len(tickers)

    # Expected annual drift and volatility by asset class
    class_params = {
        "US Equity": (0.105, 0.175, 100.0),
        "Intl Equity": (0.082, 0.185, 65.0),
        "Fixed Income": (0.042, 0.068, 100.0),
        "Alternatives": (0.068, 0.145, 120.0),
    }

    mu_vec = np.zeros(n_assets)
    sig_vec = np.zeros(n_assets)
    p0_vec = np.zeros(n_assets)

    for i, t in enumerate(tickers):
        a_class = ASSET_UNIVERSE.get(t, {}).get("class", "US Equity")
        ann_ret, ann_vol, p0 = class_params.get(a_class, (0.08, 0.16, 100.0))
        # Slight deterministic variation per ticker
        seed_offset = (sum(ord(ch) for ch in t) % 11 - 5) * 0.002
        mu_vec[i] = ann_ret + seed_offset
        sig_vec[i] = max(0.04, ann_vol + seed_offset * 0.5)
        p0_vec[i] = p0

    # Build positive-definite correlation matrix
    base_corr = np.full((n_assets, n_assets), 0.35)
    np.fill_diagonal(base_corr, 1.0)
    for i, ti in enumerate(tickers):
        ci = ASSET_UNIVERSE.get(ti, {}).get("class", "US Equity")
        for j, tj in enumerate(tickers):
            if i == j:
                continue
            cj = ASSET_UNIVERSE.get(tj, {}).get("class", "US Equity")
            if ci == cj:
                base_corr[i, j] = 0.72
            elif "Equity" in ci and "Equity" in cj:
                base_corr[i, j] = 0.62
            elif "Fixed Income" in (ci, cj):
                base_corr[i, j] = -0.10 if "Equity" in (ci + cj) else 0.25
            else:
                base_corr[i, j] = 0.20

    eigvals, eigvecs = np.linalg.eigh(base_corr)
    eigvals = np.maximum(eigvals, 1e-4)
    corr_pd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = np.diag(1.0 / np.sqrt(np.diag(corr_pd)))
    corr_pd = d_inv @ corr_pd @ d_inv

    rng = np.random.default_rng(42)
    z = rng.standard_normal((n_days, n_assets))
    chol = np.linalg.cholesky(corr_pd)
    correlated_z = z @ chol.T

    dt = 1.0 / 252.0
    daily_drift = (mu_vec - 0.5 * sig_vec**2) * dt
    daily_shock = correlated_z * sig_vec * math.sqrt(dt)
    log_returns = np.vstack([np.zeros((1, n_assets)), daily_drift + daily_shock])[1:]

    prices = p0_vec * np.exp(np.cumsum(log_returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


@st.cache_data(ttl=3600, show_spinner=False)
def load_market_data(
    tickers: Tuple[str, ...], years_history: int = 3
) -> Tuple[pd.DataFrame, bool, str]:
    """
    Fetches historical daily close prices via yfinance.
    Returns (prices_df, used_live_data, status_message).
    """
    ticker_list = list(dict.fromkeys(tickers))
    end_dt = pd.Timestamp.today().normalize()
    start_dt = end_dt - pd.DateOffset(years=years_history)

    try:
        raw = yf.download(
            tickers=ticker_list,
            start=start_dt.strftime("%Y-%m-%d"),
            end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if raw is None or raw.empty:
            fb = generate_fallback_prices(ticker_list, start_dt, end_dt)
            return fb, False, "Live market feed returned empty data; using simulated fallback series."

        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                prices = raw["Close"].copy()
            else:
                prices = raw.xs(raw.columns.levels[0][0], axis=1, level=0).copy()
        else:
            col = "Close" if "Close" in raw.columns else raw.columns[0]
            prices = raw[[col]].copy()
            prices.columns = [ticker_list[0]]

        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices = prices.sort_index().ffill().bfill().dropna(how="all")

        # Ensure every requested ticker exists; synthesize missing ones if partial download occurred
        missing = [t for t in ticker_list if t not in prices.columns or prices[t].isna().all()]
        if missing:
            fb_missing = generate_fallback_prices(missing, start_dt, end_dt).reindex(prices.index).ffill().bfill()
            for m in missing:
                prices[m] = fb_missing[m]

        prices = prices[ticker_list].dropna()
        if len(prices) < 30:
            fb = generate_fallback_prices(ticker_list, start_dt, end_dt)
            return fb, False, "Insufficient live trading days retrieved; using simulated fallback series."

        return prices, True, "Live adjusted historical prices loaded via Yahoo Finance."

    except Exception as exc:
        fb = generate_fallback_prices(ticker_list, start_dt, end_dt)
        return fb, False, f"Live feed unavailable ({type(exc).__name__}); using simulated fallback series."


# ---------------------------------------------------------------------------
# Quantitative Analytics & Portfolio Optimization (MPT / Markowitz)
# ---------------------------------------------------------------------------
def compute_portfolio_metrics(
    returns: pd.DataFrame, weights: np.ndarray, risk_free_rate: float = 0.04
) -> Dict[str, float]:
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)

    port_daily = returns.values @ w
    mean_daily = float(np.mean(port_daily))
    vol_daily = float(np.std(port_daily, ddof=1))

    ann_return = mean_daily * 252.0
    ann_volatility = vol_daily * math.sqrt(252.0)
    sharpe = (ann_return - risk_free_rate) / ann_volatility if ann_volatility > 1e-10 else 0.0

    downside = port_daily[port_daily < 0]
    downside_dev = float(np.std(downside, ddof=1)) * math.sqrt(252.0) if len(downside) > 1 else 1e-8
    sortino = (ann_return - risk_free_rate) / downside_dev if downside_dev > 1e-10 else 0.0

    cumulative = np.cumprod(1.0 + port_daily)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max
    max_drawdown = float(np.min(drawdowns))

    return {
        "ann_return": ann_return,
        "ann_volatility": ann_volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "daily_series": pd.Series(port_daily, index=returns.index),
    }


def optimize_portfolios(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.04,
    max_weight: float = 0.45,
) -> Dict:
    """
    Computes Minimum-Variance, Maximum-Sharpe, and Efficient Frontier portfolios
    using SciPy SLSQP optimization.
    """
    n = returns.shape[1]
    mean_ret = returns.mean().values * 252.0
    cov_mat = returns.cov().values * 252.0 + np.eye(n) * 1e-8

    init_w = np.repeat(1.0 / n, n)
    bounds = tuple((0.0, min(1.0, max(max_weight, 1.0 / n + 0.05))) for _ in range(n))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def port_vol(w: np.ndarray) -> float:
        return float(math.sqrt(max(0.0, w.T @ cov_mat @ w)))

    def port_ret(w: np.ndarray) -> float:
        return float(w.T @ mean_ret)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = port_vol(w)
        if vol < 1e-10:
            return 1e6
        return -((port_ret(w) - risk_free_rate) / vol)

    # 1. Minimum Variance Portfolio
    res_min_var = minimize(
        port_vol, init_w, method="SLSQP", bounds=bounds, constraints=[sum_constraint]
    )
    w_min_var = res_min_var.x if res_min_var.success else init_w
    w_min_var = np.clip(w_min_var, 0.0, 1.0)
    w_min_var /= np.sum(w_min_var)

    # 2. Maximum Sharpe Portfolio
    res_max_sr = minimize(
        neg_sharpe, init_w, method="SLSQP", bounds=bounds, constraints=[sum_constraint]
    )
    w_max_sr = res_max_sr.x if res_max_sr.success else init_w
    w_max_sr = np.clip(w_max_sr, 0.0, 1.0)
    w_max_sr /= np.sum(w_max_sr)

    # 3. Efficient Frontier across target returns
    min_r = max(float(np.min(mean_ret)), port_ret(w_min_var))
    max_r = max(min_r + 0.01, float(np.max(mean_ret)) * 0.98)
    target_returns = np.linspace(min_r, max_r, 28)

    frontier_vols: List[float] = []
    frontier_rets: List[float] = []
    frontier_weights: List[np.ndarray] = []

    for r_targ in target_returns:
        cons = [
            sum_constraint,
            {"type": "eq", "fun": lambda w, rt=r_targ: port_ret(w) - rt},
        ]
        res_ef = minimize(port_vol, init_w, method="SLSQP", bounds=bounds, constraints=cons)
        if res_ef.success:
            w_ef = np.clip(res_ef.x, 0.0, 1.0)
            w_ef /= np.sum(w_ef)
            frontier_vols.append(port_vol(w_ef))
            frontier_rets.append(port_ret(w_ef))
            frontier_weights.append(w_ef)

    return {
        "min_var_weights": w_min_var,
        "max_sharpe_weights": w_max_sr,
        "frontier_vols": frontier_vols,
        "frontier_rets": frontier_rets,
        "frontier_weights": frontier_weights,
        "asset_mean_returns": mean_ret,
        "asset_vols": np.sqrt(np.diag(cov_mat)),
        "cov_matrix": cov_mat,
    }


def run_monte_carlo(
    initial_capital: float,
    monthly_contribution: float,
    years: int,
    expected_ann_return: float,
    expected_ann_vol: float,
    n_sims: int = 1000,
    seed: int = 123,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Simulates monthly portfolio paths using Geometric Brownian Motion with
    periodic monthly contributions.
    """
    steps = max(12, years * 12)
    dt = 1.0 / 12.0
    mu = float(np.clip(expected_ann_return, -0.20, 0.35))
    sigma = float(np.clip(expected_ann_vol, 0.02, 0.75))

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((steps, n_sims))
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * math.sqrt(dt) * z
    growth_factors = np.exp(drift + diffusion)

    paths = np.zeros((steps + 1, n_sims))
    paths[0, :] = initial_capital

    for t in range(1, steps + 1):
        paths[t, :] = paths[t - 1, :] * growth_factors[t - 1, :] + monthly_contribution

    percentiles = {
        "p10": np.percentile(paths, 10, axis=1),
        "p25": np.percentile(paths, 25, axis=1),
        "p50": np.percentile(paths, 50, axis=1),
        "p75": np.percentile(paths, 75, axis=1),
        "p90": np.percentile(paths, 90, axis=1),
    }
    return paths, percentiles


def compute_risk_management_report(
    tickers: List[str],
    target_weights: np.ndarray,
    current_weights: np.ndarray,
    cov_matrix: np.ndarray,
    portfolio_value: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    w_t = np.asarray(target_weights, dtype=float)
    w_t = w_t / np.sum(w_t)
    w_c = np.asarray(current_weights, dtype=float)
    w_c = w_c / np.sum(w_c)

    port_var = float(w_t.T @ cov_matrix @ w_t)
    port_vol = math.sqrt(max(1e-12, port_var))
    mrc = (cov_matrix @ w_t) / port_vol  # Marginal Risk Contribution
    crc = w_t * mrc  # Component Risk Contribution
    pct_risk = crc / port_vol if port_vol > 0 else np.repeat(1.0 / len(w_t), len(w_t))

    # Diversification metrics
    hhi_target = float(np.sum(w_t**2))
    eff_bets_target = (1.0 / hhi_target) if hhi_target > 0 else float(len(w_t))

    standalone_vols = np.sqrt(np.maximum(1e-12, np.diag(cov_matrix)))
    weighted_standalone_vol = float(np.sum(w_t * standalone_vols))
    diversification_ratio = (
        weighted_standalone_vol / port_vol if port_vol > 1e-10 else 1.0
    )

    rows = []
    for i, t in enumerate(tickers):
        drift = float(w_c[i] - w_t[i])
        target_val = float(w_t[i] * portfolio_value)
        current_val = float(w_c[i] * portfolio_value)
        trade_val = target_val - current_val
        rows.append(
            {
                "Ticker": t,
                "Asset Name": ASSET_UNIVERSE.get(t, {}).get("name", t),
                "Asset Class": ASSET_UNIVERSE.get(t, {}).get("class", "Other"),
                "Target Weight (%)": round(w_t[i] * 100, 2),
                "Current Weight (%)": round(w_c[i] * 100, 2),
                "Drift (% pts)": round(drift * 100, 2),
                "Target Value ($)": round(target_val, 2),
                "Suggested Trade ($)": round(trade_val, 2),
                "Risk Contribution (%)": round(float(pct_risk[i]) * 100, 2),
            }
        )

    df_risk = pd.DataFrame(rows)
    summary = {
        "hhi": hhi_target,
        "eff_bets": eff_bets_target,
        "div_ratio": diversification_ratio,
        "max_weight_pct": float(np.max(w_t)) * 100.0,
        "max_drift_pct": float(np.max(np.abs(w_c - w_t))) * 100.0,
        "total_turnover_dollars": float(np.sum(np.abs(df_risk["Suggested Trade ($)"]))) * 0.5,
    }
    return df_risk, summary


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()

    # Header Banner
    st.markdown(
        """
        <div class="hero-banner">
            <h1>ApexQuant AI — Investment Robo-Advisor & Portfolio Studio</h1>
            <p>Investor profiling, AI-guided allocation, Markowitz optimization, benchmark analytics, Monte Carlo forecasting & risk controls.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("Global Portfolio Settings")
        selected_tickers = st.multiselect(
            "Select Investable Universe",
            options=list(ASSET_UNIVERSE.keys()),
            default=["SPY", "QQQ", "VEA", "AGG", "IEF", "GLD"],
            format_func=lambda x: f"{x} — {ASSET_UNIVERSE[x]['name']}",
        )

        if len(selected_tickers) < 2:
            st.error("Please select at least **2 assets** for portfolio optimization and diversification.")
            st.stop()

        years_history = st.slider("Historical Lookback (Years)", min_value=1, max_value=10, value=3)
        risk_free_rate = (
            st.slider("Annual Risk-Free Rate (%)", min_value=0.0, max_value=8.0, value=4.0, step=0.25)
            / 100.0
        )
        benchmark_ticker = st.selectbox(
            "Benchmark Index",
            options=list(BENCHMARKS.keys()),
            format_func=lambda x: f"{x} — {BENCHMARKS[x]}",
        )

        st.divider()
        st.caption(
            "Note: Hypothetical projections and simulated fallbacks do not guarantee real-world performance."
        )

    # Load Market Data & Benchmark
    fetch_tuple = tuple(sorted(set(selected_tickers + [benchmark_ticker])))
    with st.spinner("Fetching market history and computing quantitative models..."):
        all_prices, is_live, data_status = load_market_data(fetch_tuple, years_history=years_history)

    prices = all_prices[selected_tickers].copy()
    benchmark_prices = all_prices[benchmark_ticker].copy()
    returns = prices.pct_change().dropna()
    benchmark_returns = benchmark_prices.pct_change().dropna().reindex(returns.index).fillna(0.0)

    if len(returns) < 20:
        st.error("Not enough return observations to compute reliable covariance and risk metrics.")
        st.stop()

    status_icon = "🟢" if is_live else "🟡"
    st.caption(f"{status_icon} **Market Data Status:** {data_status}")

    # Compute current investor profile & AI allocation
    risk_score, profile_name = calculate_risk_score(
        q_drawdown=st.session_state.q_drawdown,
        q_experience=st.session_state.q_experience,
        q_liquidity=st.session_state.q_liquidity,
        q_income_stability=st.session_state.q_income_stability,
        time_horizon_years=st.session_state.time_horizon_years,
        investment_objective=st.session_state.investment_objective,
    )

    ai_weights_dict, ai_rationale = generate_ai_allocation(
        tickers=selected_tickers,
        profile_name=profile_name,
        risk_score=risk_score,
        time_horizon_years=st.session_state.time_horizon_years,
        investment_objective=st.session_state.investment_objective,
    )
    ai_weights = np.array([ai_weights_dict[t] for t in selected_tickers], dtype=float)

    # Sync or initialize custom weights when universe changes
    if (
        st.session_state.custom_weights is None
        or set(st.session_state.custom_weights.keys()) != set(selected_tickers)
    ):
        st.session_state.custom_weights = ai_weights_dict.copy()

    # Optimize MPT portfolios
    opt_data = optimize_portfolios(returns, risk_free_rate=risk_free_rate, max_weight=0.45)
    min_var_w = opt_data["min_var_weights"]
    max_sr_w = opt_data["max_sharpe_weights"]

    # Active portfolio weights default to AI Recommended allocation
    active_weights = ai_weights.copy()

    # Primary Navigation Tabs
    tabs = st.tabs(
        [
            "1. Investor Profile & AI Recs",
            "2. MPT Optimization",
            "3. Market & Benchmark Analysis",
            "4. Portfolio Dashboard",
            "5. Forecasting & Monte Carlo",
            "6. Risk Management",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Investor Profiling & AI-Powered Recommendations
    # -----------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Investor Profile Assessment")
        with st.form("investor_profile_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                investor_name = st.text_input("Investor Name", value=st.session_state.investor_name)
                financial_goal = st.selectbox(
                    "Primary Financial Goal",
                    [
                        "Long-Term Wealth & Retirement",
                        "Home Purchase / Major Milestone",
                        "Passive Income Generation",
                        "Generational Legacy",
                    ],
                    index=[
                        "Long-Term Wealth & Retirement",
                        "Home Purchase / Major Milestone",
                        "Passive Income Generation",
                        "Generational Legacy",
                    ].index(st.session_state.financial_goal),
                )
            with c2:
                investment_objective = st.selectbox(
                    "Investment Objective",
                    [
                        "Capital Preservation",
                        "Steady Income",
                        "Balanced Growth",
                        "Aggressive Capital Appreciation",
                    ],
                    index=[
                        "Capital Preservation",
                        "Steady Income",
                        "Balanced Growth",
                        "Aggressive Capital Appreciation",
                    ].index(st.session_state.investment_objective),
                )
                time_horizon_years = st.slider(
                    "Investment Time Horizon (Years)",
                    min_value=1,
                    max_value=30,
                    value=int(st.session_state.time_horizon_years),
                )
            with c3:
                investment_amount = st.number_input(
                    "Initial Investment Amount ($)",
                    min_value=500.0,
                    max_value=50_000_000.0,
                    value=float(st.session_state.investment_amount),
                    step=1000.0,
                )
                monthly_contribution = st.number_input(
                    "Monthly Contribution ($)",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=float(st.session_state.monthly_contribution),
                    step=100.0,
                )

            st.markdown("#### Risk Tolerance Questionnaire")
            q1, q2 = st.columns(2)
            with q1:
                q_drawdown = st.selectbox(
                    "If your portfolio dropped 20% in a market downturn, what would you do?",
                    [
                        "Sell immediately to prevent further losses",
                        "Feel anxious and reduce exposure",
                        "Hold steady and look for rebalancing opportunities",
                        "Buy more aggressively at lower prices",
                    ],
                    index=[
                        "Sell immediately to prevent further losses",
                        "Feel anxious and reduce exposure",
                        "Hold steady and look for rebalancing opportunities",
                        "Buy more aggressively at lower prices",
                    ].index(st.session_state.q_drawdown),
                )
                q_liquidity = st.selectbox(
                    "When might you need to withdraw a major portion of these funds?",
                    [
                        "Within 1-2 years",
                        "3-5 years",
                        "More than 5 years before I need most of this capital",
                    ],
                    index=[
                        "Within 1-2 years",
                        "3-5 years",
                        "More than 5 years before I need most of this capital",
                    ].index(st.session_state.q_liquidity),
                )
            with q2:
                q_experience = st.selectbox(
                    "Investment Knowledge & Experience",
                    [
                        "Beginner (New to investing)",
                        "Intermediate (ETFs, index funds, basic risk metrics)",
                        "Experienced (Comfortable with volatility and asset allocation)",
                    ],
                    index=[
                        "Beginner (New to investing)",
                        "Intermediate (ETFs, index funds, basic risk metrics)",
                        "Experienced (Comfortable with volatility and asset allocation)",
                    ].index(st.session_state.q_experience),
                )
                q_income_stability = st.selectbox(
                    "Current Income & Cash-Flow Stability",
                    [
                        "Variable / Uncertain",
                        "Moderate / Transitioning",
                        "High / Steady salary or diversified income streams",
                    ],
                    index=[
                        "Variable / Uncertain",
                        "Moderate / Transitioning",
                        "High / Steady salary or diversified income streams",
                    ].index(st.session_state.q_income_stability),
                )

            submitted = st.form_submit_button("Generate AI Strategy & Recommendation", type="primary")
            if submitted:
                st.session_state.investor_name = investor_name.strip() or "Investor"
                st.session_state.financial_goal = financial_goal
                st.session_state.investment_objective = investment_objective
                st.session_state.time_horizon_years = int(time_horizon_years)
                st.session_state.investment_amount = float(investment_amount)
                st.session_state.monthly_contribution = float(monthly_contribution)
                st.session_state.q_drawdown = q_drawdown
                st.session_state.q_liquidity = q_liquidity
                st.session_state.q_experience = q_experience
                st.session_state.q_income_stability = q_income_stability
                st.session_state.profile_completed = True
                st.rerun()

        # Recompute after potential update
        risk_score, profile_name = calculate_risk_score(
            q_drawdown=st.session_state.q_drawdown,
            q_experience=st.session_state.q_experience,
            q_liquidity=st.session_state.q_liquidity,
            q_income_stability=st.session_state.q_income_stability,
            time_horizon_years=st.session_state.time_horizon_years,
            investment_objective=st.session_state.investment_objective,
        )
        ai_weights_dict, ai_rationale = generate_ai_allocation(
            tickers=selected_tickers,
            profile_name=profile_name,
            risk_score=risk_score,
            time_horizon_years=st.session_state.time_horizon_years,
            investment_objective=st.session_state.investment_objective,
        )
        active_weights = np.array([ai_weights_dict[t] for t in selected_tickers], dtype=float)

        st.divider()
        st.subheader("AI-Powered Investment Recommendation")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Risk Profile", profile_name)
        m2.metric("Risk Score", f"{risk_score} / 100")
        m3.metric("Initial Capital", f"${st.session_state.investment_amount:,.0f}")
        m4.metric("Time Horizon", f"{st.session_state.time_horizon_years} Years")

        left_col, right_col = st.columns([1.15, 1])
        with left_col:
            st.markdown('<div class="rec-card">', unsafe_allow_html=True)
            st.markdown(f"**Prepared For:** {st.session_state.investor_name} — *{st.session_state.financial_goal}*")
            st.write(RISK_PROFILES[profile_name]["summary"])
            for bullet in ai_rationale + RISK_PROFILES[profile_name]["strategy_notes"]:
                st.markdown(f"- {bullet}")
            st.markdown("</div>", unsafe_allow_html=True)

            rec_df = pd.DataFrame(
                [
                    {
                        "Ticker": t,
                        "Asset": ASSET_UNIVERSE[t]["name"],
                        "Class": ASSET_UNIVERSE[t]["class"],
                        "Weight (%)": round(ai_weights_dict[t] * 100, 2),
                        "Allocation ($)": round(
                            ai_weights_dict[t] * st.session_state.investment_amount, 2
                        ),
                    }
                    for t in selected_tickers
                ]
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

        with right_col:
            fig_pie = px.pie(
                rec_df,
                values="Allocation ($)",
                names="Ticker",
                hole=0.45,
                title="AI Recommended Allocation ($)",
                hover_data=["Asset", "Weight (%)"],
            )
            fig_pie.update_layout(margin=dict(t=45, b=10, l=10, r=10), height=380)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Risk & Hypothetical Notice:</strong> AI-generated allocations and backtested or projected metrics are
                hypothetical models based on historical/simulated return assumptions and user inputs. Actual future returns,
                correlations, and volatility may differ materially, and no return or capital preservation is guaranteed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # TAB 2: Modern Portfolio Theory & Markowitz Optimization
    # -----------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Modern Portfolio Theory (MPT) & Markowitz Frontier")
        st.write(
            "Using historical sample mean returns and covariance, SciPy's SLSQP optimizer solves for the "
            "**Minimum-Variance Portfolio**, **Maximum-Sharpe Portfolio**, and **Efficient Frontier**."
        )

        # Generate random feasible portfolios for scatter context
        rng = np.random.default_rng(7)
        n_assets = len(selected_tickers)
        rand_w = rng.dirichlet(np.ones(n_assets), size=600)
        rand_w = np.clip(rand_w, 0.0, 0.45)
        rand_w = rand_w / np.sum(rand_w, axis=1, keepdims=True)
        rand_rets = rand_w @ opt_data["asset_mean_returns"]
        rand_vols = np.sqrt(np.einsum("ni,ij,nj->n", rand_w, opt_data["cov_matrix"], rand_w))
        rand_sharpes = (rand_rets - risk_free_rate) / np.maximum(rand_vols, 1e-8)

        mv_metrics = compute_portfolio_metrics(returns, min_var_w, risk_free_rate=risk_free_rate)
        ms_metrics = compute_portfolio_metrics(returns, max_sr_w, risk_free_rate=risk_free_rate)
        ai_metrics = compute_portfolio_metrics(returns, active_weights, risk_free_rate=risk_free_rate)

        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=rand_vols * 100,
                y=rand_rets * 100,
                mode="markers",
                name="Sampled Portfolios",
                marker=dict(
                    size=5,
                    color=rand_sharpes,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Sharpe"),
                    opacity=0.45,
                ),
            )
        )
        if opt_data["frontier_vols"]:
            fig_ef.add_trace(
                go.Scatter(
                    x=np.array(opt_data["frontier_vols"]) * 100,
                    y=np.array(opt_data["frontier_rets"]) * 100,
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(color="#0f766e", width=3),
                )
            )
        fig_ef.add_trace(
            go.Scatter(
                x=[mv_metrics["ann_volatility"] * 100],
                y=[mv_metrics["ann_return"] * 100],
                mode="markers",
                name="Minimum Variance",
                marker=dict(color="#2563eb", size=13, symbol="diamond"),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[ms_metrics["ann_volatility"] * 100],
                y=[ms_metrics["ann_return"] * 100],
                mode="markers",
                name="Maximum Sharpe",
                marker=dict(color="#dc2626", size=14, symbol="star"),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=[ai_metrics["ann_volatility"] * 100],
                y=[ai_metrics["ann_return"] * 100],
                mode="markers",
                name=f"AI ({profile_name})",
                marker=dict(color="#f59e0b", size=13, symbol="circle"),
            )
        )
        fig_ef.update_layout(
            title="Efficient Frontier & Optimal Portfolios (Annualized %)",
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Annualized Expected Return (%)",
            height=460,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_ef, use_container_width=True)

        comp_df = pd.DataFrame(
            {
                "Ticker": selected_tickers,
                "Asset": [ASSET_UNIVERSE[t]["name"] for t in selected_tickers],
                f"AI ({profile_name}) %": np.round(active_weights * 100, 2),
                "Min-Variance %": np.round(min_var_w * 100, 2),
                "Max-Sharpe %": np.round(max_sr_w * 100, 2),
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Min-Variance Portfolio",
            f"{mv_metrics['ann_return']*100:.2f}% Ret",
            f"{mv_metrics['ann_volatility']*100:.2f}% Vol | SR {mv_metrics['sharpe_ratio']:.2f}",
        )
        s2.metric(
            "Max-Sharpe Portfolio",
            f"{ms_metrics['ann_return']*100:.2f}% Ret",
            f"{ms_metrics['ann_volatility']*100:.2f}% Vol | SR {ms_metrics['sharpe_ratio']:.2f}",
        )
        s3.metric(
            f"AI ({profile_name}) Portfolio",
            f"{ai_metrics['ann_return']*100:.2f}% Ret",
            f"{ai_metrics['ann_volatility']*100:.2f}% Vol | SR {ai_metrics['sharpe_ratio']:.2f}",
        )

    # -----------------------------------------------------------------------
    # TAB 3: Market & Benchmark Analysis
    # -----------------------------------------------------------------------
    with tabs[2]:
        st.subheader(f"Market Performance vs. Benchmark ({benchmark_ticker})")

        norm_prices = (prices / prices.iloc[0]) * 100.0
        norm_bench = (benchmark_prices / benchmark_prices.iloc[0]) * 100.0
        port_daily_ret = returns.values @ active_weights
        port_index = (1.0 + pd.Series(port_daily_ret, index=returns.index)).cumprod() * 100.0
        bench_index = (1.0 + benchmark_returns).cumprod() * 100.0

        fig_bench = go.Figure()
        fig_bench.add_trace(
            go.Scatter(
                x=port_index.index,
                y=port_index.values,
                mode="lines",
                name=f"AI Portfolio ({profile_name})",
                line=dict(width=3, color="#0f766e"),
            )
        )
        fig_bench.add_trace(
            go.Scatter(
                x=bench_index.index,
                y=bench_index.values,
                mode="lines",
                name=f"Benchmark ({benchmark_ticker})",
                line=dict(width=2.5, dash="dash", color="#475569"),
            )
        )
        fig_bench.update_layout(
            title="Normalized Cumulative Growth (Base = 100)",
            xaxis_title="Date",
            yaxis_title="Indexed Value",
            height=380,
        )
        st.plotly_chart(fig_bench, use_container_width=True)

        c_left, c_right = st.columns([1.15, 1])
        with c_left:
            st.markdown("#### Individual Asset Performance Summary")
            asset_stats = []
            for t in selected_tickers:
                r_s = returns[t]
                ann_r = float(r_s.mean() * 252)
                ann_v = float(r_s.std(ddof=1) * math.sqrt(252))
                sr = (ann_r - risk_free_rate) / ann_v if ann_v > 1e-10 else 0.0
                cum = (1.0 + r_s).cumprod()
                mdd = float(((cum - cum.cummax()) / cum.cummax()).min())
                tot_r = float((prices[t].iloc[-1] / prices[t].iloc[0]) - 1.0)
                asset_stats.append(
                    {
                        "Ticker": t,
                        "Total Return (%)": round(tot_r * 100, 2),
                        "Ann. Return (%)": round(ann_r * 100, 2),
                        "Ann. Volatility (%)": round(ann_v * 100, 2),
                        "Sharpe": round(sr, 2),
                        "Max Drawdown (%)": round(mdd * 100, 2),
                    }
                )
            st.dataframe(pd.DataFrame(asset_stats), use_container_width=True, hide_index=True)

        with c_right:
            st.markdown("#### Return Correlation Matrix")
            corr_df = returns.corr()
            fig_corr = px.imshow(
                corr_df,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            fig_corr.update_layout(margin=dict(t=20, b=10, l=10, r=10), height=350)
            st.plotly_chart(fig_corr, use_container_width=True)

        with st.expander("View Normalized Constituent Asset Price Series (Base = 100)"):
            st.line_chart(norm_prices, height=280)

    # -----------------------------------------------------------------------
    # TAB 4: Portfolio Dashboard
    # -----------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Portfolio Performance & Risk Dashboard")

        strategy_choice = st.radio(
            "Select Portfolio Strategy to Inspect",
            options=["AI Recommended", "Maximum Sharpe", "Minimum Variance"],
            horizontal=True,
        )

        if strategy_choice == "Maximum Sharpe":
            dash_w = max_sr_w
        elif strategy_choice == "Minimum Variance":
            dash_w = min_var_w
        else:
            dash_w = active_weights

        dash_metrics = compute_portfolio_metrics(returns, dash_w, risk_free_rate=risk_free_rate)
        initial_cap = float(st.session_state.investment_amount)
        historical_val_series = initial_cap * (1.0 + dash_metrics["daily_series"]).cumprod()
        latest_val = float(historical_val_series.iloc[-1])
        total_pnl = latest_val - initial_cap
        total_pnl_pct = (total_pnl / initial_cap) * 100.0 if initial_cap > 0 else 0.0

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Hypothetical Value", f"${latest_val:,.0f}", f"{total_pnl_pct:+.2f}%")
        k2.metric("Annualized Return", f"{dash_metrics['ann_return']*100:.2f}%")
        k3.metric("Annualized Volatility", f"{dash_metrics['ann_volatility']*100:.2f}%")
        k4.metric("Sharpe Ratio", f"{dash_metrics['sharpe_ratio']:.2f}")
        k5.metric("Max Drawdown", f"{dash_metrics['max_drawdown']*100:.2f}%")

        d_left, d_right = st.columns([1.4, 1])
        with d_left:
            fig_val = go.Figure()
            fig_val.add_trace(
                go.Scatter(
                    x=historical_val_series.index,
                    y=historical_val_series.values,
                    mode="lines",
                    name="Portfolio Value ($)",
                    fill="tozeroy",
                    line=dict(color="#0f766e", width=2.5),
                    fillcolor="rgba(15, 118, 110, 0.12)",
                )
            )
            fig_val.update_layout(
                title=f"Hypothetical Growth of ${initial_cap:,.0f} ({strategy_choice})",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                height=360,
            )
            st.plotly_chart(fig_val, use_container_width=True)

            # Drawdown chart
            cum_series = (1.0 + dash_metrics["daily_series"]).cumprod()
            dd_series = ((cum_series - cum_series.cummax()) / cum_series.cummax()) * 100.0
            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=dd_series.index,
                    y=dd_series.values,
                    mode="lines",
                    name="Drawdown (%)",
                    fill="tozeroy",
                    line=dict(color="#dc2626", width=2),
                    fillcolor="rgba(220, 38, 38, 0.14)",
                )
            )
            fig_dd.update_layout(
                title="Historical Drawdown Profile (%)",
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                height=260,
            )
            st.plotly_chart(fig_dd, use_container_width=True)

        with d_right:
            alloc_df = pd.DataFrame(
                {
                    "Ticker": selected_tickers,
                    "Asset Class": [ASSET_UNIVERSE[t]["class"] for t in selected_tickers],
                    "Weight (%)": np.round(dash_w * 100, 2),
                    "Value ($)": np.round(dash_w * latest_val, 2),
                }
            )
            fig_alloc = px.bar(
                alloc_df.sort_values("Weight (%)", ascending=True),
                x="Weight (%)",
                y="Ticker",
                orientation="h",
                color="Asset Class",
                title="Current Strategy Weights (%)",
            )
            fig_alloc.update_layout(height=360, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_alloc, use_container_width=True)

            st.dataframe(alloc_df, use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # TAB 5: Investment Forecasting, Scenario Analysis & Monte Carlo
    # -----------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Investment Forecasting, Scenario Analysis & Monte Carlo")

        f_c1, f_c2, f_c3 = st.columns(3)
        with f_c1:
            proj_years = st.slider(
                "Projection Horizon (Years)",
                min_value=1,
                max_value=35,
                value=int(st.session_state.time_horizon_years),
                key="proj_horizon_slider",
            )
        with f_c2:
            mc_sims = st.select_slider(
                "Monte Carlo Paths",
                options=[250, 500, 1000, 2500],
                value=1000,
            )
        with f_c3:
            use_custom_assumptions = st.checkbox("Override Expected Return / Vol", value=False)

        base_metrics = compute_portfolio_metrics(returns, active_weights, risk_free_rate=risk_free_rate)
        exp_ret = float(np.clip(base_metrics["ann_return"], 0.03, 0.16))
        exp_vol = float(np.clip(base_metrics["ann_volatility"], 0.05, 0.30))

        if use_custom_assumptions:
            o1, o2 = st.columns(2)
            exp_ret = o1.slider("Expected Annual Return (%)", 1.0, 20.0, round(exp_ret * 100, 2), 0.25) / 100.0
            exp_vol = o2.slider("Expected Annual Volatility (%)", 3.0, 40.0, round(exp_vol * 100, 2), 0.50) / 100.0

        p0 = float(st.session_state.investment_amount)
        pmt = float(st.session_state.monthly_contribution)

        # 1. Compound Growth & Scenario Analysis (Bear / Base / Bull)
        months = np.arange(0, proj_years * 12 + 1)
        years_axis = months / 12.0

        def compound_path(ann_r: float) -> np.ndarray:
            r_m = ann_r / 12.0
            vals = np.empty_like(years_axis, dtype=float)
            vals[0] = p0
            for m in range(1, len(months)):
                vals[m] = vals[m - 1] * (1.0 + r_m) + pmt
            return vals

        bear_r = exp_ret - 1.0 * exp_vol
        bull_r = exp_ret + 0.75 * exp_vol
        bear_path = compound_path(bear_r)
        base_path = compound_path(exp_ret)
        bull_path = compound_path(bull_r)
        contrib_path = p0 + pmt * months

        fig_scen = go.Figure()
        fig_scen.add_trace(
            go.Scatter(x=years_axis, y=bull_path, mode="lines", name=f"Bull Scenario ({bull_r*100:.1f}%/yr)", line=dict(color="#16a34a", width=2.5))
        )
        fig_scen.add_trace(
            go.Scatter(x=years_axis, y=base_path, mode="lines", name=f"Base Compound ({exp_ret*100:.1f}%/yr)", line=dict(color="#0f766e", width=3))
        )
        fig_scen.add_trace(
            go.Scatter(x=years_axis, y=bear_path, mode="lines", name=f"Bear Scenario ({bear_r*100:.1f}%/yr)", line=dict(color="#dc2626", width=2.5, dash="dot"))
        )
        fig_scen.add_trace(
            go.Scatter(x=years_axis, y=contrib_path, mode="lines", name="Cumulative Contributions ($)", line=dict(color="#64748b", width=2, dash="dash"))
        )
        fig_scen.update_layout(
            title="Compound Growth & Scenario Analysis",
            xaxis_title="Years",
            yaxis_title="Projected Value ($)",
            height=380,
        )
        st.plotly_chart(fig_scen, use_container_width=True)

        # 2. Monte Carlo Simulation (GBM)
        mc_paths, pcts = run_monte_carlo(
            initial_capital=p0,
            monthly_contribution=pmt,
            years=proj_years,
            expected_ann_return=exp_ret,
            expected_ann_vol=exp_vol,
            n_sims=mc_sims,
        )

        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Scatter(
                x=years_axis,
                y=pcts["p90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                name="90th Percentile",
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=years_axis,
                y=pcts["p10"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(15, 118, 110, 0.16)",
                line=dict(width=0),
                name="10th–90th Percentile Band",
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=years_axis,
                y=pcts["p50"],
                mode="lines",
                name="Median Outcome (50th %ile)",
                line=dict(color="#0f766e", width=3),
            )
        )
        fig_mc.add_trace(
            go.Scatter(
                x=years_axis,
                y=pcts["p10"],
                mode="lines",
                name="Conservative Tail (10th %ile)",
                line=dict(color="#ea580c", width=2, dash="dash"),
            )
        )
        fig_mc.update_layout(
            title=f"Monte Carlo Simulation ({mc_sims:,} Paths, {proj_years}-Year Horizon)",
            xaxis_title="Years",
            yaxis_title="Simulated Portfolio Value ($)",
            height=400,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Total Contributed", f"${contrib_path[-1]:,.0f}")
        mc2.metric("MC 10th Percentile", f"${pcts['p10'][-1]:,.0f}")
        mc3.metric("MC Median (50th)", f"${pcts['p50'][-1]:,.0f}")
        mc4.metric("MC 90th Percentile", f"${pcts['p90'][-1]:,.0f}")

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Hypothetical Projection Disclaimer:</strong> Compound growth curves, Bear/Base/Bull scenarios,
                and Monte Carlo simulations rely on stochastic assumptions and historical/simulated parameters. They are
                <strong>not guarantees</strong> of future performance.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # TAB 6: Risk Management, Concentration & Rebalancing
    # -----------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Risk Management, Concentration & Rebalancing")
        st.write(
            "Adjust current holdings below to simulate market drift, inspect marginal/component risk "
            "contributions, check concentration thresholds, and calculate rebalancing trades."
        )

        # Allow interactive current drift simulation
        with st.expander("Simulate Current Portfolio Drift (Optional)", expanded=False):
            st.caption("Adjust unnormalized current weights; they will automatically normalize to 100%.")
            drift_cols = st.columns(min(4, len(selected_tickers)))
            raw_curr = []
            for idx, t in enumerate(selected_tickers):
                col = drift_cols[idx % len(drift_cols)]
                default_pct = round(float(st.session_state.custom_weights.get(t, active_weights[idx])) * 100, 1)
                val = col.number_input(f"{t} Current (%)", min_value=0.0, max_value=100.0, value=default_pct, step=1.0, key=f"curr_{t}")
                raw_curr.append(val)
            if sum(raw_curr) > 0:
                curr_w = np.array(raw_curr, dtype=float) / sum(raw_curr)
                st.session_state.custom_weights = {t: float(curr_w[i]) for i, t in enumerate(selected_tickers)}
            else:
                curr_w = active_weights.copy()

        port_val = float(st.session_state.investment_amount)
        risk_df, risk_summary = compute_risk_management_report(
            tickers=selected_tickers,
            target_weights=active_weights,
            current_weights=curr_w,
            cov_matrix=opt_data["cov_matrix"],
            portfolio_value=port_val,
        )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Effective # of Bets", f"{risk_summary['eff_bets']:.2f} / {len(selected_tickers)}")
        r2.metric("Diversification Ratio", f"{risk_summary['div_ratio']:.2f}x")
        r3.metric("Max Target Weight", f"{risk_summary['max_weight_pct']:.1f}%")
        r4.metric("Est. Rebalance Volume", f"${risk_summary['total_turnover_dollars']:,.0f}")

        # Concentration & Drift Alerts
        drift_threshold = st.slider("Rebalancing Drift Alert Threshold (% pts)", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
        if risk_summary["max_weight_pct"] > 45.0:
            st.warning(f"Concentration Alert: Highest target weight is {risk_summary['max_weight_pct']:.1f}% (above 45.0% guide).")
        if risk_summary["max_drift_pct"] >= drift_threshold:
            st.info(
                f"Rebalancing Triggered: Maximum weight drift is {risk_summary['max_drift_pct']:.1f} percentage points "
                f"(at or above your {drift_threshold:.1f}% threshold)."
            )
        else:
            st.success(
                f"Within Tolerance: Maximum drift ({risk_summary['max_drift_pct']:.1f}% pts) is below your {drift_threshold:.1f}% threshold."
            )

        rm_left, rm_right = st.columns([1.25, 1])
        with rm_left:
            st.markdown("#### Target vs. Current Weights & Rebalancing Trades")
            st.dataframe(risk_df, use_container_width=True, hide_index=True)

        with rm_right:
            fig_rc = px.bar(
                risk_df,
                x="Ticker",
                y="Risk Contribution (%)",
                color="Asset Class",
                title="Component Risk Contribution (% of Portfolio Vol)",
            )
            fig_rc.update_layout(height=360, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_rc, use_container_width=True)


if __name__ == "__main__":
    main()
