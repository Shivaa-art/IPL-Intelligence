# ============================================================
# IPL INTELLIGENCE
# Cricket Analytics & Match Prediction System
# ============================================================

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="IPL Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    [data-testid="stMetric"] {
        background-color: #171b26;
        border: 1px solid #292f3d;
        padding: 15px;
        border-radius: 10px;
    }
    .section-heading {
        font-size: 25px;
        font-weight: 700;
        margin-bottom: 12px;
    }
    .small-note {
        color: #aab2c0;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🏏 IPL INTELLIGENCE")
st.caption("Cricket Analytics • Player Performance • Match Predictions")

# ------------------------------------------------------------
# 2. PATHS AND DATA LOADING
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MATCHES_PATH = os.path.join(BASE_DIR, "data", "matches_clean.csv")
DELIVERIES_PATH = os.path.join(BASE_DIR, "data", "ipl_integrated_data.csv")

SCORE_MODEL_PATH = os.path.join(BASE_DIR, "models", "score_models.pkl")
WIN_MODEL_PATH = os.path.join(BASE_DIR, "models", "win_models.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "model_features.pkl")


@st.cache_data
def load_csv(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, low_memory=False)


@st.cache_resource
def load_pickle(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as file:
            return pickle.load(file)
    except Exception as error:
        st.warning(f"Could not load model file {os.path.basename(path)}: {error}")
        return None
    
@st.cache_resource
def load_joblib(path):
    if not os.path.exists(path):
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception as error:
        st.warning(f"Could not load model {os.path.basename(path)}: {error}")
        return None


matches = load_csv(MATCHES_PATH)
deliveries = load_csv(DELIVERIES_PATH)

score_models = load_joblib(SCORE_MODEL_PATH)
win_models = load_joblib(WIN_MODEL_PATH)
model_features = load_pickle(FEATURES_PATH)


# ------------------------------------------------------------
# 3. DATA PREPARATION
# ------------------------------------------------------------

if matches is None:
    st.error(
        "Could not find data/matches_clean.csv. "
        "Check that your project has the correct data folder."
    )
    st.stop()

if deliveries is None:
    st.error(
        "Could not find data/ipl_integrated_data.csv. "
        "Check that your project has the correct data folder."
    )
    st.stop()


def clean_text_columns(data):
    data = data.copy()

    for column in data.select_dtypes(include=["object"]).columns:
        data[column] = data[column].str.strip()

    return data


matches = clean_text_columns(matches)
deliveries = clean_text_columns(deliveries)

# Convert numeric columns where available
for column in [
    "season_start_year", "target_runs", "target_overs",
    "total_runs", "batsman_runs", "extra_runs",
    "is_wicket", "is_super_over", "over", "inning"
]:
    if column in matches.columns:
        matches[column] = pd.to_numeric(matches[column], errors="coerce")

    if column in deliveries.columns:
        deliveries[column] = pd.to_numeric(deliveries[column], errors="coerce")


# Ensure season column exists
if "season" not in matches.columns and "season_start_year" in matches.columns:
    matches["season"] = matches["season_start_year"].astype("Int64").astype(str)

if "season" not in deliveries.columns and "season_start_year" in deliveries.columns:
    deliveries["season"] = deliveries["season_start_year"].astype("Int64").astype(str)


# Standardize date
if "date" in matches.columns:
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")

# Exclude super overs for standard ball-by-ball analysis
regular_deliveries = deliveries.copy()

if "is_super_over" in regular_deliveries.columns:
    regular_deliveries = regular_deliveries[
        regular_deliveries["is_super_over"].fillna(0) == 0
    ]

# Create a consistent match ID column
if "match_id" not in regular_deliveries.columns and "id" in regular_deliveries.columns:
    regular_deliveries["match_id"] = regular_deliveries["id"]

if "match_id" not in matches.columns and "id" in matches.columns:
    matches["match_id"] = matches["id"]


# ------------------------------------------------------------
# 4. COMMON HELPER FUNCTIONS
# ------------------------------------------------------------

def first_existing_column(data, candidates):
    for column in candidates:
        if column in data.columns:
            return column
    return None


def safe_sum(data, column):
    if column not in data.columns:
        return 0
    return pd.to_numeric(data[column], errors="coerce").fillna(0).sum()


def season_sort_value(value):
    import re
    match = re.search(r"(\d{4})", str(value))
    return int(match.group(1)) if match else 0


def sort_seasons(data, column="season"):
    if column not in data.columns:
        return data

    result = data.copy()
    result["_season_sort"] = result[column].apply(season_sort_value)
    result = result.sort_values("_season_sort")
    return result.drop(columns="_season_sort")


def get_legal_balls(data):
    """Count legal deliveries, excluding wides and no-balls."""
    if "total_runs" not in data.columns:
        return pd.Series(1, index=data.index)

    illegal = pd.Series(False, index=data.index)

    if "extras_type" in data.columns:
        illegal = data["extras_type"].str.lower().isin(["wides", "noballs"])

    return (~illegal).astype(int)


def get_bowler_runs(data):
    """Runs charged to the bowler, excluding byes, leg-byes and penalty."""
    runs = pd.to_numeric(
        data.get("total_runs", pd.Series(0, index=data.index)),
        errors="coerce"
    ).fillna(0)

    if "extras_type" in data.columns:
        excluded = data["extras_type"].str.lower().isin(
            ["byes", "legbyes", "penalty"]
        )
        runs = runs.where(~excluded, 0)

    return runs


def get_bowler_wickets(data):
    """Wickets credited to the bowler."""
    credited_dismissals = [
        "bowled",
        "caught",
        "caught and bowled",
        "lbw",
        "stumped",
        "hit wicket"
    ]

    if "dismissal_kind" not in data.columns:
        return pd.Series(0, index=data.index)

    return (
        data["dismissal_kind"]
        .str.lower()
        .isin(credited_dismissals)
        .astype(int)
    )


def get_batter_dismissals(data):
    """Dismissals excluding retired hurt."""
    if "player_dismissed" not in data.columns:
        return pd.Series(0, index=data.index)

    dismissed = data["player_dismissed"].notna()
    if "dismissal_kind" in data.columns:
        retired_hurt = data["dismissal_kind"].str.lower().eq("retired hurt")
        dismissed = dismissed & ~retired_hurt

    return dismissed.astype(int)


def get_model_from_collection(collection):
    """
    Supports either a single model or a dictionary of trained models.
    If a dictionary is supplied, the first available model is selected.
    """
    if collection is None:
        return None, None

    if isinstance(collection, dict):
        if not collection:
            return None, None

        # Prefer a model whose name suggests it was selected as best.
        preferred = [
            key for key in collection
            if "best" in str(key).lower()
        ]

        selected_key = preferred[0] if preferred else list(collection.keys())[0]
        return collection[selected_key], str(selected_key)

    return collection, "Loaded model"


def get_feature_list(feature_dictionary, key, fallback):
    if isinstance(feature_dictionary, dict):
        value = feature_dictionary.get(key)
        if isinstance(value, (list, tuple)):
            return list(value)

    return fallback


def predict_with_model(model, input_data):
    """Return a numeric prediction from a fitted model."""
    prediction = model.predict(input_data)
    return float(np.asarray(prediction).reshape(-1)[0])


# ------------------------------------------------------------
# 5. SIDEBAR NAVIGATION
# ------------------------------------------------------------

st.sidebar.title("🏏 IPL Intelligence")
st.sidebar.caption("Analytics Control Centre")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Team Analytics",
        "Venue Analytics",
        "Player Analytics",
        "Score Predictor",
        "Win Predictor"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Project: IPL Intelligence")
st.sidebar.caption("Data coverage: 2008–2024")
st.sidebar.caption("Built with Python + Streamlit + Machine Learning")


# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================

if page == "Dashboard":

    st.header("📊 IPL Overview Dashboard")
    st.write("A complete overview of IPL matches, teams, runs and season trends.")

    total_matches = len(matches)

    total_runs = safe_sum(regular_deliveries, "total_runs")

    total_teams = set()

    for column in ["team1", "team2"]:
        if column in matches.columns:
            total_teams.update(matches[column].dropna().unique())

    total_players = set()

    for column in ["batter", "bowler"]:
        if column in regular_deliveries.columns:
            total_players.update(regular_deliveries[column].dropna().unique())

    total_venues = (
        matches["venue"].nunique()
        if "venue" in matches.columns else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Matches", f"{total_matches:,}")
    col2.metric("Total Runs", f"{total_runs:,.0f}")
    col3.metric("Teams", f"{len(total_teams)}")
    col4.metric("Players", f"{len(total_players)}")

    col5, col6, col7 = st.columns(3)

    col5.metric("Venues", f"{total_venues}")
    col6.metric(
        "Total Wickets",
        f"{safe_sum(regular_deliveries, 'is_wicket'):,.0f}"
    )
    col7.metric(
        "Seasons",
        f"{matches['season'].nunique() if 'season' in matches.columns else 0}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Matches Across Seasons")

        if "season" in matches.columns:
            season_matches = (
                matches.groupby("season")
                .size()
                .reset_index(name="Matches")
            )

            season_matches = sort_seasons(season_matches)

            fig = px.bar(
                season_matches,
                x="season",
                y="Matches",
                text="Matches",
                template="plotly_dark",
                title="Match Distribution Across IPL Seasons"
            )

            fig.update_layout(
                xaxis_title="Season",
                yaxis_title="Number of Matches"
            )

            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top Teams by Wins")

        if "winner" in matches.columns:
            wins = (
                matches[matches["winner"].notna()]
                .groupby("winner")
                .size()
                .reset_index(name="Wins")
                .sort_values("Wins", ascending=False)
                .head(10)
            )

            fig = px.bar(
                wins,
                x="Wins",
                y="winner",
                orientation="h",
                text="Wins",
                template="plotly_dark",
                title="Top 10 Teams by Match Wins"
            )

            fig.update_layout(
                yaxis_title="Team",
                xaxis_title="Wins",
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Run Distribution by Innings")

        if {"inning", "total_runs"}.issubset(regular_deliveries.columns):
            innings_runs = (
                regular_deliveries.groupby("inning")["total_runs"]
                .sum()
                .reset_index()
            )

            innings_runs["inning"] = innings_runs["inning"].astype(str)

            fig = px.pie(
                innings_runs,
                names="inning",
                values="total_runs",
                hole=0.45,
                template="plotly_dark",
                title="Total Runs by Innings"
            )

            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Most Common Dismissal Types")

        if "dismissal_kind" in regular_deliveries.columns:
            dismissals = (
                regular_deliveries[
                    regular_deliveries["dismissal_kind"].notna()
                ]
                .groupby("dismissal_kind")
                .size()
                .reset_index(name="Count")
                .sort_values("Count", ascending=False)
            )

            fig = px.bar(
                dismissals,
                x="dismissal_kind",
                y="Count",
                template="plotly_dark",
                title="Dismissal Distribution"
            )

            fig.update_layout(xaxis_title="Dismissal Type")

            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Dataset Preview")

    with st.expander("View Match Dataset"):
        st.dataframe(matches.head(20), use_container_width=True)

    with st.expander("View Ball-by-Ball Dataset"):
        st.dataframe(regular_deliveries.head(20), use_container_width=True)


# ============================================================
# PAGE 2 — TEAM ANALYTICS
# ============================================================

elif page == "Team Analytics":

    st.header("🏆 Team Analytics")
    st.write("Explore team wins, performance and scoring patterns.")

    if "winner" not in matches.columns:
        st.error("The match dataset does not contain a winner column.")
        st.stop()

    team_wins = (
        matches[matches["winner"].notna()]
        .groupby("winner")
        .size()
        .reset_index(name="Wins")
        .sort_values("Wins", ascending=False)
    )

    teams = sorted(
        set(matches.get("team1", pd.Series(dtype=str)).dropna().unique())
        | set(matches.get("team2", pd.Series(dtype=str)).dropna().unique())
    )

    selected_team = st.selectbox(
        "Select a team",
        teams
    )

    team_matches = matches[
        (matches.get("team1") == selected_team)
        | (matches.get("team2") == selected_team)
    ].copy()

    team_wins_count = (
        team_matches["winner"].eq(selected_team).sum()
        if "winner" in team_matches.columns else 0
    )

    team_losses = (
        team_matches[
            team_matches["winner"].notna()
            & (team_matches["winner"] != selected_team)
        ].shape[0]
    )

    no_result = (
        team_matches["winner"].isna().sum()
        if "winner" in team_matches.columns else 0
    )

    win_percentage = (
        team_wins_count / len(team_matches) * 100
        if len(team_matches) else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Matches Played", len(team_matches))
    c2.metric("Wins", int(team_wins_count))
    c3.metric("Losses", int(team_losses))
    c4.metric("Win Percentage", f"{win_percentage:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Team Win Distribution")

        fig = px.bar(
            team_wins,
            x="winner",
            y="Wins",
            text="Wins",
            template="plotly_dark",
            title="Total Wins by Team"
        )

        fig.update_layout(xaxis_title="Team", yaxis_title="Wins")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader(f"{selected_team}: Match Results")

        result_data = pd.DataFrame({
            "Result": ["Wins", "Losses", "No Result"],
            "Matches": [
                int(team_wins_count),
                int(team_losses),
                int(no_result)
            ]
        })

        fig = px.pie(
            result_data,
            names="Result",
            values="Matches",
            hole=0.45,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Season-wise Team Performance")

    if "season" in team_matches.columns:
        season_performance = (
            team_matches.assign(
                Team_Win=team_matches["winner"].eq(selected_team).astype(int)
            )
            .groupby("season")
            .agg(
                Matches=("Team_Win", "count"),
                Wins=("Team_Win", "sum")
            )
            .reset_index()
        )

        season_performance = sort_seasons(season_performance)

        fig = px.bar(
            season_performance,
            x="season",
            y="Wins",
            text="Wins",
            template="plotly_dark",
            title=f"{selected_team} — Wins by Season"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            season_performance.drop(columns=[], errors="ignore"),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Team Match History")

    display_columns = [
        column for column in [
            "date", "season", "team1", "team2",
            "venue", "toss_winner", "toss_decision",
            "winner", "result"
        ]
        if column in team_matches.columns
    ]

    st.dataframe(
        team_matches[display_columns].sort_values(
            "date", ascending=False
        ) if "date" in display_columns else team_matches[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 3 — VENUE ANALYTICS
# ============================================================

elif page == "Venue Analytics":

    st.header("🏟️ Venue Analytics")
    st.write("Understand how IPL matches and scoring patterns vary across venues.")

    if "venue" not in matches.columns:
        st.error("The match dataset does not contain a venue column.")
        st.stop()

    venue_summary = (
        matches.groupby("venue")
        .agg(
            Matches=("match_id", "nunique")
            if "match_id" in matches.columns
            else ("venue", "size")
        )
        .reset_index()
        .sort_values("Matches", ascending=False)
    )

    venue_list = sorted(matches["venue"].dropna().unique())

    selected_venue = st.selectbox(
        "Select a venue",
        venue_list
    )

    venue_matches = matches[matches["venue"] == selected_venue].copy()

    venue_ids = (
        venue_matches["match_id"].dropna().unique()
        if "match_id" in venue_matches.columns
        else []
    )

    venue_deliveries = regular_deliveries[
        regular_deliveries["match_id"].isin(venue_ids)
    ].copy()

    total_venue_runs = safe_sum(venue_deliveries, "total_runs")

    venue_wickets = safe_sum(venue_deliveries, "is_wicket")

    venue_match_count = (
        venue_matches["match_id"].nunique()
        if "match_id" in venue_matches.columns
        else len(venue_matches)
    )

    avg_runs_per_match = (
        total_venue_runs / venue_match_count
        if venue_match_count else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Matches", f"{venue_match_count:,}")
    c2.metric("Total Runs", f"{total_venue_runs:,.0f}")
    c3.metric("Total Wickets", f"{venue_wickets:,.0f}")
    c4.metric("Runs per Match", f"{avg_runs_per_match:,.1f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Top Venues by Matches")

        fig = px.bar(
            venue_summary.head(15),
            x="Matches",
            y="venue",
            orientation="h",
            template="plotly_dark",
            title="Top 15 IPL Venues"
        )

        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Runs by Innings at Selected Venue")

        if {"inning", "total_runs"}.issubset(venue_deliveries.columns):
            innings_summary = (
                venue_deliveries.groupby("inning")["total_runs"]
                .sum()
                .reset_index()
            )

            innings_summary["inning"] = innings_summary["inning"].astype(str)

            fig = px.bar(
                innings_summary,
                x="inning",
                y="total_runs",
                text="total_runs",
                template="plotly_dark",
                title="Runs by Innings"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Venue Match Results")

    if "winner" in venue_matches.columns:
        venue_wins = (
            venue_matches[venue_matches["winner"].notna()]
            .groupby("winner")
            .size()
            .reset_index(name="Wins")
            .sort_values("Wins", ascending=False)
        )

        fig = px.bar(
            venue_wins,
            x="winner",
            y="Wins",
            text="Wins",
            template="plotly_dark",
            title="Team Wins at Selected Venue"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Venue Match Records")

    st.dataframe(
        venue_matches,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# PAGE 4 — PLAYER ANALYTICS
# ============================================================

elif page == "Player Analytics":

    st.header("👤 Player Analytics")
    st.write("Explore batting, bowling, player profiles and player comparisons.")

    if "batter" not in regular_deliveries.columns:
        st.error("The ball-by-ball dataset does not contain a batter column.")
        st.stop()

    player_tabs = st.tabs([
        "Batting Analytics",
        "Bowling Analytics",
        "Player Profile",
        "Player Comparison"
    ])

    # --------------------------------------------------------
    # BATTING ANALYTICS
    # --------------------------------------------------------

    with player_tabs[0]:

        st.subheader("🏏 Batting Performance")

        batting_data = regular_deliveries.copy()

        batting_data["batsman_runs"] = pd.to_numeric(
            batting_data.get(
                "batsman_runs",
                pd.Series(0, index=batting_data.index)
            ),
            errors="coerce"
        ).fillna(0)

        batting_data["legal_ball"] = get_legal_balls(batting_data)

        batting_data["dismissal_count"] = get_batter_dismissals(
            batting_data
        )

        batting_data["fours"] = (
            batting_data["batsman_runs"] == 4
        ).astype(int)

        batting_data["sixes"] = (
            batting_data["batsman_runs"] == 6
        ).astype(int)

        batting_stats = (
            batting_data.groupby("batter")
            .agg(
                Runs=("batsman_runs", "sum"),
                Balls_Faced=("legal_ball", "sum"),
                Fours=("fours", "sum"),
                Sixes=("sixes", "sum"),
                Dismissals=("dismissal_count", "sum")
            )
            .reset_index()
        )

        batting_stats["Average"] = np.where(
            batting_stats["Dismissals"] > 0,
            batting_stats["Runs"] / batting_stats["Dismissals"],
            np.nan
        )

        batting_stats["Strike_Rate"] = np.where(
            batting_stats["Balls_Faced"] > 0,
            batting_stats["Runs"] / batting_stats["Balls_Faced"] * 100,
            0
        )

        if "match_id" in batting_data.columns:
            player_matches = (
                batting_data.groupby("batter")["match_id"]
                .nunique()
                .reset_index(name="Matches")
            )

            batting_stats = batting_stats.merge(
                player_matches,
                on="batter",
                how="left"
            )

        batting_stats = batting_stats.sort_values(
            "Runs", ascending=False
        )

        min_runs = st.slider(
            "Minimum career runs",
            min_value=0,
            max_value=int(batting_stats["Runs"].max()),
            value=500,
            step=100
        )

        filtered_batting = batting_stats[
            batting_stats["Runs"] >= min_runs
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric("Batters", len(batting_stats))
        c2.metric("Total Runs", f"{batting_stats['Runs'].sum():,.0f}")
        c3.metric(
            "Highest Individual Career Runs",
            f"{batting_stats['Runs'].max():,.0f}"
        )

        left, right = st.columns(2)

        with left:
            fig = px.bar(
                filtered_batting.head(10),
                x="Runs",
                y="batter",
                orientation="h",
                template="plotly_dark",
                title="Top 10 Run Scorers"
            )

            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        with right:
            fig = px.scatter(
                filtered_batting,
                x="Strike_Rate",
                y="Average",
                size="Runs",
                hover_name="batter",
                template="plotly_dark",
                title="Batting Average vs Strike Rate"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Batting Leaderboard")

        st.dataframe(
            filtered_batting.round(2),
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # BOWLING ANALYTICS
    # --------------------------------------------------------

    with player_tabs[1]:

        st.subheader("🎯 Bowling Performance")

        bowling_data = regular_deliveries.copy()

        bowling_data["bowler_runs"] = get_bowler_runs(bowling_data)
        bowling_data["legal_ball"] = get_legal_balls(bowling_data)
        bowling_data["bowler_wickets"] = get_bowler_wickets(
            bowling_data
        )

        bowling_stats = (
            bowling_data.groupby("bowler")
            .agg(
                Runs_Conceded=("bowler_runs", "sum"),
                Legal_Balls=("legal_ball", "sum"),
                Wickets=("bowler_wickets", "sum")
            )
            .reset_index()
        )

        bowling_stats["Overs"] = bowling_stats["Legal_Balls"] / 6

        bowling_stats["Economy"] = np.where(
            bowling_stats["Legal_Balls"] > 0,
            bowling_stats["Runs_Conceded"] * 6
            / bowling_stats["Legal_Balls"],
            0
        )

        bowling_stats["Average"] = np.where(
            bowling_stats["Wickets"] > 0,
            bowling_stats["Runs_Conceded"]
            / bowling_stats["Wickets"],
            np.nan
        )

        bowling_stats["Strike_Rate"] = np.where(
            bowling_stats["Wickets"] > 0,
            bowling_stats["Legal_Balls"]
            / bowling_stats["Wickets"],
            np.nan
        )

        if "match_id" in bowling_data.columns:
            bowler_matches = (
                bowling_data.groupby("bowler")["match_id"]
                .nunique()
                .reset_index(name="Matches")
            )

            bowling_stats = bowling_stats.merge(
                bowler_matches,
                on="bowler",
                how="left"
            )

        bowling_stats = bowling_stats.sort_values(
            "Wickets", ascending=False
        )

        min_wickets = st.slider(
            "Minimum wickets",
            min_value=0,
            max_value=int(bowling_stats["Wickets"].max()),
            value=20,
            step=5
        )

        filtered_bowling = bowling_stats[
            bowling_stats["Wickets"] >= min_wickets
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric("Bowlers", len(bowling_stats))
        c2.metric("Total Wickets", f"{bowling_stats['Wickets'].sum():,.0f}")
        c3.metric(
            "Highest Wicket Taker",
            str(bowling_stats.iloc[0]["bowler"])
        )

        left, right = st.columns(2)

        with left:
            fig = px.bar(
                filtered_bowling.head(10),
                x="Wickets",
                y="bowler",
                orientation="h",
                template="plotly_dark",
                title="Top 10 Wicket Takers"
            )

            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        with right:
            fig = px.scatter(
                filtered_bowling,
                x="Economy",
                y="Average",
                size="Wickets",
                hover_name="bowler",
                template="plotly_dark",
                title="Bowling Economy vs Average"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Bowling Leaderboard")

        st.dataframe(
            filtered_bowling.round(2),
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # PLAYER PROFILE
    # --------------------------------------------------------

    with player_tabs[2]:

        st.subheader("👤 Individual Player Profile")

        player_names = sorted(
            set(regular_deliveries["batter"].dropna().unique())
            | set(regular_deliveries["bowler"].dropna().unique())
        )

        selected_player = st.selectbox(
            "Choose a player",
            player_names,
            key="profile_player"
        )

        player_batting = batting_stats[
            batting_stats["batter"] == selected_player
        ]

        player_bowling = bowling_stats[
            bowling_stats["bowler"] == selected_player
        ]

        batted = not player_batting.empty
        bowled = not player_bowling.empty

        p1, p2, p3, p4 = st.columns(4)

        if batted:
            batter_row = player_batting.iloc[0]
            p1.metric("Runs", f"{batter_row['Runs']:,.0f}")
            p2.metric("Batting Average", f"{batter_row['Average']:.2f}")
        else:
            batter_row = None
            p1.metric("Runs", "0")
            p2.metric("Batting Average", "N/A")

        if bowled:
            bowler_row = player_bowling.iloc[0]
            p3.metric("Wickets", f"{bowler_row['Wickets']:,.0f}")
            p4.metric("Economy", f"{bowler_row['Economy']:.2f}")
        else:
            bowler_row = None
            p3.metric("Wickets", "0")
            p4.metric("Economy", "N/A")

        st.divider()

        player_data = regular_deliveries[
            (regular_deliveries["batter"] == selected_player)
            | (regular_deliveries["bowler"] == selected_player)
        ].copy()

        if "season" in player_data.columns:

            batting_by_season = (
                player_data[player_data["batter"] == selected_player]
                .groupby("season")["batsman_runs"]
                .sum()
                .reset_index(name="Runs")
            )

            batting_by_season = sort_seasons(batting_by_season)

            bowling_by_season = (
                player_data[player_data["bowler"] == selected_player]
                .assign(Wicket=get_bowler_wickets(
                    player_data[player_data["bowler"] == selected_player]
                ))
                .groupby("season")["Wicket"]
                .sum()
                .reset_index(name="Wickets")
            )

            bowling_by_season = sort_seasons(bowling_by_season)

            left, right = st.columns(2)

            with left:
                st.markdown("**Runs by Season**")

                if not batting_by_season.empty:
                    fig = px.bar(
                        batting_by_season,
                        x="season",
                        y="Runs",
                        template="plotly_dark"
                    )

                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No batting data available.")

            with right:
                st.markdown("**Wickets by Season**")

                if not bowling_by_season.empty:
                    fig = px.bar(
                        bowling_by_season,
                        x="season",
                        y="Wickets",
                        template="plotly_dark"
                    )

                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No bowling data available.")

        with st.expander("View Player Ball-by-Ball Records"):
            st.dataframe(
                player_data,
                use_container_width=True,
                hide_index=True
            )

    # --------------------------------------------------------
    # PLAYER COMPARISON
    # --------------------------------------------------------

    with player_tabs[3]:

        st.subheader("⚖️ Compare Two Players")

        comparison_players = sorted(
            set(regular_deliveries["batter"].dropna().unique())
            | set(regular_deliveries["bowler"].dropna().unique())
        )

        col1, col2 = st.columns(2)

        with col1:
            player_one = st.selectbox(
                "Player 1",
                comparison_players,
                index=0,
                key="compare_player_one"
            )

        with col2:
            default_two = 1 if len(comparison_players) > 1 else 0

            player_two = st.selectbox(
                "Player 2",
                comparison_players,
                index=default_two,
                key="compare_player_two"
            )

        if player_one == player_two:
            st.warning("Select two different players to compare.")
        else:

            bat_one = batting_stats[
                batting_stats["batter"] == player_one
            ]

            bat_two = batting_stats[
                batting_stats["batter"] == player_two
            ]

            bowl_one = bowling_stats[
                bowling_stats["bowler"] == player_one
            ]

            bowl_two = bowling_stats[
                bowling_stats["bowler"] == player_two
            ]

            def stat_value(data, column):
                if data.empty:
                    return 0
                return float(data.iloc[0][column])

            comparison = pd.DataFrame({
                "Metric": [
                    "Runs",
                    "Batting Average",
                    "Strike Rate",
                    "Fours",
                    "Sixes",
                    "Wickets",
                    "Bowling Economy"
                ],
                player_one: [
                    stat_value(bat_one, "Runs"),
                    stat_value(bat_one, "Average"),
                    stat_value(bat_one, "Strike_Rate"),
                    stat_value(bat_one, "Fours"),
                    stat_value(bat_one, "Sixes"),
                    stat_value(bowl_one, "Wickets"),
                    stat_value(bowl_one, "Economy")
                ],
                player_two: [
                    stat_value(bat_two, "Runs"),
                    stat_value(bat_two, "Average"),
                    stat_value(bat_two, "Strike_Rate"),
                    stat_value(bat_two, "Fours"),
                    stat_value(bat_two, "Sixes"),
                    stat_value(bowl_two, "Wickets"),
                    stat_value(bowl_two, "Economy")
                ]
            })

            st.dataframe(
                comparison.round(2),
                use_container_width=True,
                hide_index=True
            )

            batting_comparison = pd.DataFrame({
                "Player": [player_one, player_two],
                "Runs": [
                    stat_value(bat_one, "Runs"),
                    stat_value(bat_two, "Runs")
                ],
                "Average": [
                    stat_value(bat_one, "Average"),
                    stat_value(bat_two, "Average")
                ],
                "Strike Rate": [
                    stat_value(bat_one, "Strike_Rate"),
                    stat_value(bat_two, "Strike_Rate")
                ]
            })

            left, right = st.columns(2)

            with left:
                fig = px.bar(
                    batting_comparison,
                    x="Player",
                    y="Runs",
                    color="Player",
                    template="plotly_dark",
                    title="Career Runs Comparison"
                )

                st.plotly_chart(fig, use_container_width=True)

            with right:
                fig = px.bar(
                    batting_comparison,
                    x="Player",
                    y="Strike Rate",
                    color="Player",
                    template="plotly_dark",
                    title="Strike Rate Comparison"
                )

                st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 5 — FIRST-INNINGS SCORE PREDICTOR
# ============================================================

elif page == "Score Predictor":

    st.header("🔮 First-Innings Score Predictor")
    st.write(
        "Estimate the final first-innings score using the trained "
        "machine learning model."
    )

    score_model, score_model_name = get_model_from_collection(
        score_models
    )

    fallback_score_features = [
        "overs_completed",
        "current_score",
        "wickets_lost",
        "legal_balls",
        "season_start_year",
        "batting_team",
        "bowling_team",
        "venue"
    ]

    score_features = get_feature_list(
        model_features,
        "score_features",
        fallback_score_features
    )

    if score_model is None:
        st.error(
            "The score prediction model could not be loaded. "
            "Check models/score_models.pkl."
        )
    else:

        st.success(f"Model loaded: {score_model_name}")

        teams = sorted(
            set(matches.get("team1", pd.Series(dtype=str)).dropna().unique())
            | set(matches.get("team2", pd.Series(dtype=str)).dropna().unique())
        )

        venues = sorted(matches["venue"].dropna().unique())

        col1, col2 = st.columns(2)

        with col1:
            batting_team = st.selectbox(
                "Batting Team",
                teams,
                key="score_batting_team"
            )

            current_score = st.number_input(
                "Current Score",
                min_value=0,
                max_value=400,
                value=75
            )

            wickets_lost = st.number_input(
                "Wickets Lost",
                min_value=0,
                max_value=10,
                value=2
            )

            overs_completed = st.number_input(
                "Overs Completed",
                min_value=0.0,
                max_value=19.5,
                value=10.0,
                step=0.1
            )

        with col2:
            bowling_options = [team for team in teams if team != batting_team]

            bowling_team = st.selectbox(
                "Bowling Team",
                bowling_options if bowling_options else teams,
                key="score_bowling_team"
            )

            venue = st.selectbox(
                "Venue",
                venues,
                key="score_venue"
            )

            season_year = st.number_input(
                "Season Start Year",
                min_value=2008,
                max_value=2035,
                value=2024
            )

        legal_balls = int(overs_completed) * 6 + int(
            round((overs_completed - int(overs_completed)) * 10)
        )

        legal_balls = min(legal_balls, 120)

        st.caption(
            f"Calculated legal balls completed: {legal_balls}"
        )

        if st.button("Predict Final Score", type="primary"):

            if wickets_lost >= 10:
                st.error("The innings is complete because all 10 wickets are lost.")

            elif legal_balls >= 120:
                st.error("The standard 20-over innings is complete.")

            else:
                input_values = {
                    "overs_completed": float(overs_completed),
                    "current_score": float(current_score),
                    "wickets_lost": int(wickets_lost),
                    "legal_balls": int(legal_balls),
                    "season_start_year": int(season_year),
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue
                }

                input_df = pd.DataFrame([{
                    feature: input_values.get(feature, 0)
                    for feature in score_features
                }])

                try:
                    prediction = predict_with_model(
                        score_model,
                        input_df
                    )

                    predicted_score = max(
                        int(round(prediction)),
                        int(current_score)
                    )

                    st.divider()
                    st.subheader("Prediction Result")

                    st.metric(
                        "Predicted Final Score",
                        f"{predicted_score} runs"
                    )

                    st.metric(
                        "Additional Runs Expected",
                        f"{max(predicted_score - current_score, 0)} runs"
                    )

                    fig = go.Figure()

                    fig.add_trace(go.Bar(
                        x=["Current Score", "Predicted Final Score"],
                        y=[current_score, predicted_score],
                        text=[current_score, predicted_score],
                        textposition="auto"
                    ))

                    fig.update_layout(
                        template="plotly_dark",
                        title="Current Score vs Predicted Final Score",
                        yaxis_title="Runs"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                except Exception as error:
                    st.error(f"Prediction failed: {error}")
                    st.info(
                        "The saved model may expect a different feature "
                        "structure. Check model_features.pkl and the "
                        "features used during training."
                    )


# ============================================================
# PAGE 6 — SECOND-INNINGS WIN PREDICTOR
# ============================================================

elif page == "Win Predictor":

    st.header("🎯 Second-Innings Win Predictor")
    st.write(
        "Estimate the chasing team's probability of winning "
        "based on the current match situation."
    )

    win_model, win_model_name = get_model_from_collection(win_models)

    fallback_win_features = [
        "overs_completed",
        "current_score",
        "wickets_lost",
        "legal_balls",
        "target_score",
        "runs_remaining",
        "balls_remaining",
        "wickets_remaining",
        "current_run_rate",
        "required_run_rate",
        "season_start_year",
        "batting_team",
        "bowling_team",
        "venue"
    ]

    win_features = get_feature_list(
        model_features,
        "win_features",
        fallback_win_features
    )

    if win_model is None:
        st.error(
            "The win prediction model could not be loaded. "
            "Check models/win_models.pkl."
        )

    else:

        st.success(f"Model loaded: {win_model_name}")

        teams = sorted(
            set(matches.get("team1", pd.Series(dtype=str)).dropna().unique())
            | set(matches.get("team2", pd.Series(dtype=str)).dropna().unique())
        )

        venues = sorted(matches["venue"].dropna().unique())

        col1, col2 = st.columns(2)

        with col1:
            batting_team = st.selectbox(
                "Chasing Team",
                teams,
                key="win_batting_team"
            )

            current_score = st.number_input(
                "Current Score",
                min_value=0,
                max_value=400,
                value=90,
                key="win_current_score"
            )

            target_score = st.number_input(
                "Target Score",
                min_value=1,
                max_value=500,
                value=180
            )

            wickets_lost = st.number_input(
                "Wickets Lost",
                min_value=0,
                max_value=10,
                value=3,
                key="win_wickets_lost"
            )

        with col2:
            bowling_options = [team for team in teams if team != batting_team]

            bowling_team = st.selectbox(
                "Bowling Team",
                bowling_options if bowling_options else teams,
                key="win_bowling_team"
            )

            overs_completed = st.number_input(
                "Overs Completed",
                min_value=0.0,
                max_value=19.5,
                value=10.0,
                step=0.1,
                key="win_overs_completed"
            )

            venue = st.selectbox(
                "Venue",
                venues,
                key="win_venue"
            )

            season_year = st.number_input(
                "Season Start Year",
                min_value=2008,
                max_value=2035,
                value=2024,
                key="win_season_year"
            )

        legal_balls = int(overs_completed) * 6 + int(
            round((overs_completed - int(overs_completed)) * 10)
        )

        legal_balls = min(legal_balls, 120)

        runs_remaining = max(int(target_score - current_score), 0)
        balls_remaining = max(120 - legal_balls, 0)
        wickets_remaining = max(10 - int(wickets_lost), 0)

        current_run_rate = (
            current_score / (legal_balls / 6)
            if legal_balls > 0 else 0
        )

        required_run_rate = (
            runs_remaining / (balls_remaining / 6)
            if balls_remaining > 0 else 0
        )

        st.divider()

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Runs Remaining", runs_remaining)
        m2.metric("Balls Remaining", balls_remaining)
        m3.metric("Wickets Remaining", wickets_remaining)
        m4.metric("Required Run Rate", f"{required_run_rate:.2f}")

        if st.button("Predict Win Probability", type="primary"):

            if current_score >= target_score:
                st.success(
                    f"{batting_team} has already reached the target."
                )

            elif wickets_lost >= 10:
                st.error(
                    "The chasing team is all out. The prediction is not applicable."
                )

            elif balls_remaining <= 0:
                st.error(
                    "The standard 20-over innings is complete."
                )

            else:

                input_values = {
                    "overs_completed": float(overs_completed),
                    "current_score": float(current_score),
                    "wickets_lost": int(wickets_lost),
                    "legal_balls": int(legal_balls),
                    "target_score": int(target_score),
                    "runs_remaining": int(runs_remaining),
                    "balls_remaining": int(balls_remaining),
                    "wickets_remaining": int(wickets_remaining),
                    "current_run_rate": float(current_run_rate),
                    "required_run_rate": float(required_run_rate),
                    "season_start_year": int(season_year),
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue
                }

                input_df = pd.DataFrame([{
                    feature: input_values.get(feature, 0)
                    for feature in win_features
                }])

                try:
                    if hasattr(win_model, "predict_proba"):
                        probabilities = win_model.predict_proba(input_df)[0]

                        classes = list(
                            getattr(win_model, "classes_", range(len(probabilities)))
                        )

                        # Locate the positive/win class where possible.
                        positive_index = None

                        for index, class_value in enumerate(classes):
                            if str(class_value).lower() in [
                                "1", "1.0", "true", "win", "won"
                            ]:
                                positive_index = index
                                break

                        if positive_index is None:
                            positive_index = len(probabilities) - 1

                        win_probability = float(
                            probabilities[positive_index]
                        )

                    else:
                        raw_prediction = predict_with_model(
                            win_model,
                            input_df
                        )

                        win_probability = float(raw_prediction)

                        if win_probability > 1:
                            win_probability = win_probability / 100

                    win_probability = min(
                        max(win_probability, 0),
                        1
                    )

                    loss_probability = 1 - win_probability

                    st.divider()
                    st.subheader("Win Probability Result")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        f"{batting_team} Win Probability",
                        f"{win_probability * 100:.1f}%"
                    )

                    c2.metric(
                        f"{bowling_team} Win Probability",
                        f"{loss_probability * 100:.1f}%"
                    )

                    fig = go.Figure(
                        go.Pie(
                            labels=[
                                f"{batting_team} Win",
                                f"{bowling_team} Win"
                            ],
                            values=[
                                win_probability * 100,
                                loss_probability * 100
                            ],
                            hole=0.55
                        )
                    )

                    fig.update_layout(
                        template="plotly_dark",
                        title="Predicted Match Win Probability"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.caption(
                        "This is a model-based estimate, not a guaranteed match outcome."
                    )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")
                    st.info(
                        "The saved model may expect a different feature "
                        "structure. Check model_features.pkl and the "
                        "features used during training."
                    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8b93a1; padding:10px;">
        IPL Intelligence | Cricket Analytics & Machine Learning<br>
        Built with Python, Pandas, Plotly, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)