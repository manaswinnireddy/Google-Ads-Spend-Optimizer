"""
app.py
------
SME Google Ads Budget Optimizer — Streamlit frontend.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import db
import utils
import ml_engine

st.set_page_config(
    page_title="AdSpend AI — SME Budget Optimizer",
    page_icon="📊",
    layout="wide",
)

db.init_db()

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
if "processed_df" not in st.session_state:
    st.session_state.processed_df = None
if "upload_id" not in st.session_state:
    st.session_state.upload_id = None
if "sme_name" not in st.session_state:
    st.session_state.sme_name = ""
if "opt_result_df" not in st.session_state:
    st.session_state.opt_result_df = None
if "opt_summary" not in st.session_state:
    st.session_state.opt_summary = None

# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
st.sidebar.title("📊 AdSpend AI")
st.sidebar.caption("Google Ads Budget Optimizer for SMEs")
page = st.sidebar.radio(
    "Navigate",
    ["1. Upload Data", "2. Analysis Dashboard", "3. AI Budget Optimizer", "4. History"],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**How it works**\n"
    "1. Upload your Google Ads campaign export (CSV/XLSX)\n"
    "2. We clean the data & compute KPIs (CTR, CPC, ROAS...)\n"
    "3. A RandomForest model learns what drives ROAS\n"
    "4. A constrained optimizer reallocates your budget to "
    "maximize predicted revenue"
)

# ----------------------------------------------------------------------------
# PAGE 1 — Upload
# ----------------------------------------------------------------------------
if page == "1. Upload Data":
    st.title("Upload Your Google Ads Campaign Data")
    st.write(
        "Upload a CSV or Excel export from Google Ads (or any tool) with, at minimum, "
        "**Campaign name, Spend/Cost, Impressions, Clicks, Conversions, and Revenue/Conversion value.**"
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        sme_name = st.text_input("Business / SME Name", value=st.session_state.sme_name or "My Business")
        uploaded_file = st.file_uploader("Upload campaign data", type=["csv", "xlsx", "xls"])
    with col2:
        st.info("No file handy? Try a synthetic sample dataset instead.")
        use_sample = st.button("🎲 Use Sample Dataset", use_container_width=True)

    df = None
    filename = None

    if use_sample:
        df = utils.generate_sample_data(n_campaigns=14)
        filename = "sample_dataset.csv"
        st.success("Loaded a synthetic sample dataset with 14 campaigns.")

    elif uploaded_file is not None:
        try:
            df = utils.load_and_process(uploaded_file)
            filename = uploaded_file.name
            st.success(f"Processed **{len(df)}** campaigns from `{filename}`.")
        except utils.DataValidationError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not read the file: {e}")

    if df is not None:
        st.session_state.processed_df = df
        st.session_state.sme_name = sme_name
        st.session_state.opt_result_df = None
        st.session_state.opt_summary = None

        st.subheader("Cleaned & Processed Data Preview")
        st.dataframe(
            df.style.format({
                "spend": "${:,.2f}", "revenue": "${:,.2f}", "impressions": "{:,.0f}",
                "clicks": "{:,.0f}", "conversions": "{:,.1f}", "ctr": "{:.2%}",
                "cpc": "${:.2f}", "cpa": "${:.2f}", "roas": "{:.2f}x",
            }),
            use_container_width=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Spend", f"${df['spend'].sum():,.0f}")
        m2.metric("Total Revenue", f"${df['revenue'].sum():,.0f}")
        m3.metric("Blended ROAS", f"{df['revenue'].sum() / df['spend'].sum():.2f}x")
        m4.metric("Campaigns", f"{len(df)}")

        if st.button("💾 Save to Database & Continue", type="primary"):
            upload_id = db.save_upload(sme_name, filename, df)
            st.session_state.upload_id = upload_id
            st.success(f"Saved to database (Upload ID: {upload_id}). Head to **2. Analysis Dashboard** →")

# ----------------------------------------------------------------------------
# PAGE 2 — Dashboard
# ----------------------------------------------------------------------------
elif page == "2. Analysis Dashboard":
    st.title("📈 Campaign Analysis Dashboard")

    df = st.session_state.processed_df
    if df is None:
        st.warning("Please upload data first on the **1. Upload Data** page.")
        st.stop()

    st.caption(f"Business: **{st.session_state.sme_name}**")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Spend", f"${df['spend'].sum():,.0f}")
    m2.metric("Total Revenue", f"${df['revenue'].sum():,.0f}")
    m3.metric("Blended ROAS", f"{df['revenue'].sum() / df['spend'].sum():.2f}x")
    m4.metric("Avg CTR", f"{df['ctr'].mean():.2%}")
    m5.metric("Avg Conv. Rate", f"{df['conversion_rate'].mean():.2%}")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            df.sort_values("roas", ascending=False), x="campaign_name", y="roas",
            color="roas", color_continuous_scale="Blues", title="ROAS by Campaign",
        )
        fig.add_hline(y=(df["revenue"].sum() / df["spend"].sum()), line_dash="dash",
                       annotation_text="Blended ROAS", line_color="red")
        fig.update_layout(xaxis_title="", yaxis_title="ROAS (x)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = px.pie(df, names="campaign_name", values="spend", title="Current Spend Distribution", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.scatter(
            df, x="spend", y="roas", size="revenue", color="conversion_rate",
            hover_name="campaign_name", title="Spend vs ROAS (bubble = revenue)",
            color_continuous_scale="Viridis",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        fig4 = px.bar(
            df.sort_values("cpa"), x="campaign_name", y="cpa",
            title="Cost per Acquisition (CPA) by Campaign", color="cpa",
            color_continuous_scale="Reds",
        )
        fig4.update_layout(xaxis_title="", yaxis_title="CPA ($)")
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()
    st.subheader("🔍 Underperformers vs Top Performers")
    blended_roas = df["revenue"].sum() / df["spend"].sum()
    top = df[df["roas"] >= blended_roas].sort_values("roas", ascending=False)
    bottom = df[df["roas"] < blended_roas].sort_values("roas")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**✅ Above blended ROAS**")
        st.dataframe(top[["campaign_name", "spend", "roas", "conversion_rate"]]
                     .style.format({"spend": "${:,.0f}", "roas": "{:.2f}x", "conversion_rate": "{:.2%}"}),
                     use_container_width=True)
    with t2:
        st.markdown("**⚠️ Below blended ROAS**")
        st.dataframe(bottom[["campaign_name", "spend", "roas", "conversion_rate"]]
                     .style.format({"spend": "${:,.0f}", "roas": "{:.2f}x", "conversion_rate": "{:.2%}"}),
                     use_container_width=True)

# ----------------------------------------------------------------------------
# PAGE 3 — AI Budget Optimizer
# ----------------------------------------------------------------------------
elif page == "3. AI Budget Optimizer":
    st.title("🤖 AI Budget Optimizer")

    df = st.session_state.processed_df
    if df is None:
        st.warning("Please upload data first on the **1. Upload Data** page.")
        st.stop()

    current_total = df["spend"].sum()
    st.write(
        "The model learns each campaign's efficiency (CTR, CPC, conversion rate → ROAS), "
        "then reallocates your total budget — under diminishing-returns assumptions — "
        "to maximize predicted revenue."
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        total_budget = st.slider(
            "Total budget to allocate ($)",
            min_value=float(current_total * 0.3),
            max_value=float(current_total * 2.0),
            value=float(current_total),
            step=max(10.0, round(current_total * 0.01, 2)),
        )
    with c2:
        st.metric("Current Total Spend", f"${current_total:,.0f}")
        st.metric("Budget to Allocate", f"${total_budget:,.0f}")

    run = st.button("🚀 Run AI Optimization", type="primary")

    if run:
        with st.spinner("Training model & optimizing budget allocation..."):
            result_df, summary, model = ml_engine.run_full_optimization(df, total_budget)
            st.session_state.opt_result_df = result_df
            st.session_state.opt_summary = summary

    result_df = st.session_state.opt_result_df
    summary = st.session_state.opt_summary

    if result_df is not None:
        st.divider()
        st.subheader("📊 Optimization Results")

        r2_display = f"{summary['model_r2']:.3f}" if summary["model_r2"] == summary["model_r2"] else "n/a (small dataset)"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted ROAS (before)", f"{summary['roas_before']:.2f}x")
        m2.metric("Predicted ROAS (after)", f"{summary['roas_after']:.2f}x",
                   delta=f"{summary['roas_after'] - summary['roas_before']:.2f}x")
        m3.metric("Predicted Revenue Uplift", f"{summary['revenue_uplift_pct']:.1f}%")
        m4.metric("Model R²", r2_display)

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Current Spend", x=result_df["campaign_name"], y=result_df["original_spend"]))
            fig.add_trace(go.Bar(name="Recommended Spend", x=result_df["campaign_name"], y=result_df["recommended_spend"]))
            fig.update_layout(barmode="group", title="Current vs Recommended Budget Allocation", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = go.Figure(go.Waterfall(
                x=["Revenue Before", "Uplift", "Revenue After"],
                measure=["absolute", "relative", "total"],
                y=[summary["revenue_before"],
                   summary["revenue_after"] - summary["revenue_before"],
                   summary["revenue_after"]],
            ))
            fig2.update_layout(title="Predicted Revenue Impact")
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("📋 Detailed Recommendations")

        def highlight_action(row):
            color = {"Increase Budget": "background-color: #d4f4dd",
                     "Decrease Budget": "background-color: #fde2e2",
                     "Maintain Budget": "background-color: #fff7d6"}.get(row["action"], "")
            return [color] * len(row)

        st.dataframe(
            result_df.style.apply(highlight_action, axis=1).format({
                "original_spend": "${:,.2f}", "recommended_spend": "${:,.2f}",
                "spend_change_pct": "{:+.1f}%", "predicted_roas": "{:.2f}x",
                "predicted_revenue": "${:,.2f}",
            }),
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Download Recommendations (CSV)",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="budget_optimization_recommendations.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("💡 Key Takeaways")
        increases = result_df[result_df["action"] == "Increase Budget"].sort_values("spend_change_pct", ascending=False)
        decreases = result_df[result_df["action"] == "Decrease Budget"].sort_values("spend_change_pct")

        if not increases.empty:
            top_inc = increases.iloc[0]
            st.success(
                f"**Scale up:** *{top_inc['campaign_name']}* shows the strongest ROAS potential — "
                f"recommended spend change of {top_inc['spend_change_pct']:+.0f}% "
                f"(→ predicted {top_inc['predicted_roas']:.2f}x ROAS)."
            )
        if not decreases.empty:
            top_dec = decreases.iloc[0]
            st.warning(
                f"**Reduce:** *{top_dec['campaign_name']}* is underperforming relative to its spend — "
                f"recommended spend change of {top_dec['spend_change_pct']:+.0f}%."
            )

        if st.session_state.upload_id is not None:
            if st.button("💾 Save this optimization run to database"):
                run_id = db.save_optimization_run(
                    st.session_state.upload_id, total_budget,
                    summary["revenue_before"], summary["revenue_after"],
                    summary["roas_before"], summary["roas_after"],
                    summary["model_r2"] if summary["model_r2"] == summary["model_r2"] else None,
                    result_df,
                )
                st.success(f"Saved optimization run (Run ID: {run_id}) to database. See **4. History**.")
        else:
            st.info("Save your data on the **Upload** page first if you'd like to persist this run to the database.")

# ----------------------------------------------------------------------------
# PAGE 4 — History
# ----------------------------------------------------------------------------
elif page == "4. History":
    st.title("🗂️ History")

    tab1, tab2 = st.tabs(["Past Uploads", "Past Optimization Runs"])

    with tab1:
        uploads = db.list_uploads()
        if not uploads:
            st.info("No uploads saved yet.")
        else:
            up_df = pd.DataFrame(uploads)
            st.dataframe(
                up_df[["upload_id", "sme_name", "filename", "num_campaigns", "total_spend", "total_revenue", "uploaded_at"]]
                .style.format({"total_spend": "${:,.2f}", "total_revenue": "${:,.2f}"}),
                use_container_width=True,
            )
            sel = st.selectbox("View campaigns for upload ID:", up_df["upload_id"].tolist())
            if sel:
                camps = db.get_campaigns_for_upload(sel)
                st.dataframe(pd.DataFrame(camps), use_container_width=True)
            del_id = st.number_input("Delete upload by ID", min_value=0, step=1, value=0)
            if st.button("🗑️ Delete Upload") and del_id > 0:
                db.delete_upload(int(del_id))
                st.success(f"Deleted upload {del_id}.")
                st.rerun()

    with tab2:
        runs = db.list_optimization_runs()
        if not runs:
            st.info("No optimization runs saved yet.")
        else:
            runs_df = pd.DataFrame(runs)
            st.dataframe(
                runs_df[["run_id", "sme_name", "total_budget", "roas_before", "roas_after",
                         "predicted_revenue_before", "predicted_revenue_after", "created_at"]]
                .style.format({
                    "total_budget": "${:,.2f}", "roas_before": "{:.2f}x", "roas_after": "{:.2f}x",
                    "predicted_revenue_before": "${:,.2f}", "predicted_revenue_after": "${:,.2f}",
                }),
                use_container_width=True,
            )
            sel_run = st.selectbox("View recommendations for run ID:", runs_df["run_id"].tolist())
            if sel_run:
                res = db.get_results_for_run(sel_run)
                st.dataframe(pd.DataFrame(res), use_container_width=True)
