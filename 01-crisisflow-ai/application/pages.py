"""Streamlit page rendering and session-local interaction state."""
import sqlite3

import pandas as pd
import streamlit as st

from application import workspace
from scripts.verify_phase3 import held_out
from shared.batch import jsonl_text, process, read_upload, summarize
from shared.config import ConfigurationError
from shared.fixtures import FixtureProvider, samples
from shared.normalization import detect_language, normalize
from shared.prompts.extraction import VERSION
from shared.providers.base import ProviderError
from shared.routing import route
from shared.schemas import SCHEMA_VERSION


@st.cache_resource(show_spinner=False)
def embedding_resource():
    return workspace.LocalEmbeddings()


def embeddings(enabled):
    if not enabled:
        return None
    try:
        return embedding_resource()
    except (OSError, ValueError):
        st.warning("E5 weights unavailable. Exact caching remains available.")
        return None


def metrics(*items):
    for column, (name, value) in zip(st.columns(len(items)), items):
        column.metric(name, value if value is not None else "Unavailable", border=True)


def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def overview(store, records, settings, budget):
    st.write("Inspect multilingual incident reports, trace the evidence behind each field and record human review decisions.")
    metrics(("Stored incidents", len(records)), ("Pending review", sum(r["review"] == "pending" for r in records)),
            ("Live attempts", f"{budget['used']} / 8" if budget["used"] is not None else None),
            ("Remaining", budget["remaining"]))
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Processing flow")
        st.write("Report → language and routing → strict extraction → evidence checks → local registry → human review")
        st.caption("English · Malayalam · Mixed script · Unknown script")
        st.subheader("Recent incidents")
        if records:
            table(workspace.registry_rows(records[:5]))
        else:
            st.info("No local incidents yet. Choose Incident Analysis and submit a synthetic example.")
    with right:
        st.subheader("Model verification")
        table([{"Model": "GPT-OSS 20B", "Verification": "English extraction succeeded"},
               {"Model": "GPT-OSS 120B", "Verification": "Malayalam extraction succeeded"},
               {"Model": "Multilingual E5-small", "Verification": "Local CPU similarity"},
               {"Model": "Qwen 3.8 27B", "Verification": "Listed, untested"}])
        st.caption("The account listing was checked previously. This page makes no network requests.")
    st.subheader("Engineering techniques")
    modules = ["Prompt engineering", "Structured output", "Information extraction", "Model routing",
               "Semantic candidates and exact caching", "Multilingual processing",
               "Read-only tools · mocked", "Sequential batches", "LLM evaluation"]
    for column, group in zip(st.columns(3), (modules[:3], modules[3:6], modules[6:])):
        with column:
            for name in group:
                st.write(name)


def display_result(result, review="pending"):
    data, meta = result.extraction, result.metadata
    if meta.validation_warnings:
        for warning in meta.validation_warnings:
            st.warning(warning)
    metrics(("Disaster", data.disaster_type.value.title()),
            ("Affected people", data.affected_people_count if data.affected_people_count is not None else "Unknown"),
            ("Human review", review.replace("_", " ").title()), ("Latency", f"{meta.latency_ms:,.0f} ms"))
    st.write(data.incident_summary)
    st.caption(f"Humanitarian category · {data.humanitarian_category.value.replace('_', ' ')}")
    facts, requirements = st.columns(2)
    with facts:
        st.subheader("Reported facts")
        table([{"Field": name, "Value": value or "Unknown"} for name, value in [
            ("Locations", ", ".join(data.reported_locations)), ("Time", data.reported_datetime),
            ("Urgency", ", ".join(data.reported_urgency_indicators)),
            ("Infrastructure", ", ".join(data.infrastructure_damage)),
            ("Road access", data.road_accessibility), ("Electricity", data.electricity_availability)]])
    with requirements:
        st.subheader("Needs and gaps")
        for title, values in [("Medical", data.medical_requirements), ("Evacuation", data.evacuation_requirements),
                              ("Requested resources", data.reported_resource_requirements),
                              ("Possible inferred needs", data.inferred_possible_requirements),
                              ("Missing information", data.missing_information), ("Uncertainties", data.uncertainties)]:
            st.write(f"**{title}**")
            st.text(", ".join(values) or "None reported")
    with st.expander("Evidence quotations", expanded=True):
        if data.evidence:
            table([{"Field": e.field.replace("_", " "), "Source quotation": e.quote} for e in data.evidence])
        else:
            st.info("No supported quotations returned.")
    with st.expander("Processing details and duplicate suggestions"):
        st.write(f"Source · {meta.source}  |  Language · {meta.detected_language}")
        st.write(f"Route · {meta.routed_model} ({meta.routing_reason})")
        st.write(f"Actual model · {meta.actual_model or 'Unavailable'}")
        st.write(f"Tokens · {meta.total_tokens if meta.total_tokens is not None else 'Unavailable'}")
        st.write(f"Cache · {meta.cache.hit}  |  {meta.cache.reason}")
        if meta.cache.source_id:
            st.write(f"Source incident · {meta.cache.source_id}")
        if meta.cache.similarity is not None:
            st.write(f"Candidate similarity · {meta.cache.similarity:.4f}")
        st.caption("Semantic reuse is disabled. Duplicate suggestions require human review.")
        if meta.duplicates:
            table([{"Candidate": str(d.incident_id), "Similarity": round(d.similarity, 4),
                    "Matching fields": ", ".join(d.matching_facts)} for d in meta.duplicates])
        else:
            st.write("No duplicate suggestions.")
        st.json(meta.model_dump(mode="json"), expanded=False)


def analysis(store, records, settings, budget):
    fixtures = samples()
    mode = st.radio("Operating mode", ["Offline fixtures", "Live Groq"], horizontal=True, key="mode")
    live = mode == "Live Groq"
    st.caption("Offline extraction uses hand-labelled synthetic fixtures. Live requests require a separate approval.")
    selected = st.selectbox("Synthetic example", list(fixtures), key="example")
    report = st.text_area("Incident report", fixtures[selected]["report"], key=f"report_{selected}",
                          height=135, max_chars=4000)
    models = ["Automatic", settings.GROQ_PRIMARY_MODEL, settings.GROQ_FALLBACK_MODEL,
              settings.GROQ_COMPARISON_MODEL]
    chosen = st.selectbox("Model selection", list(dict.fromkeys(models)), key="model")
    model = None if chosen == "Automatic" else chosen
    try:
        normalized = normalize(report)
        language = detect_language(normalized)
        decision = route(normalized, language, settings, model)
        st.caption(f"Detected · {language}   |   Routed model · {decision.model}   |   {decision.reason}")
    except (ValueError, ConfigurationError):
        st.warning("Enter a valid report and choose a supported model.")
        return
    use_e5 = st.checkbox("Check local similarity and potential duplicates", value=True, key="use_e5")
    confirmed = False
    if live:
        scope = budget["scope"]
        if scope:
            st.info(f"Next verification · {scope[0]} with {scope[1]} · ceiling {budget['used'] + 1} of 8")
            if not settings.MAX_LIVE_REQUESTS:
                ceiling = st.selectbox(
                    "Approved cumulative ceiling for this session", [0, budget["used"] + 1],
                    format_func=lambda limit: str(limit) if limit else "0 · Live locked",
                    key=f"ceiling_{budget['used']}",
                )
                settings = settings.model_copy(update={"MAX_LIVE_REQUESTS": ceiling})
                budget = workspace.budget(settings, budget["used"])
        if not budget["available"]:
            st.warning("Live requests are locked. A separately approved one-request ceiling is required.")
        confirmed = st.checkbox("I approve one synthetic Groq request for the displayed scope", key=f"confirm_{budget['used']}")
        if scope and (normalized != fixtures[scope[0]]["report"] or decision.model != scope[1]):
            st.warning("Select the approved synthetic report and model before submitting.")
            confirmed = False
    fingerprint = (mode, normalized, model, use_e5)
    if st.button("Analyze", type="primary", disabled=live and not (confirmed and budget["available"])):
        st.session_state.pop("analysis_result", None)
        try:
            with st.spinner("Checking the report and its evidence…"):
                result = workspace.analyze_incident(
                    report, model, settings, store, live=live, confirmed=confirmed,
                    embedder=embeddings(use_e5))
            st.session_state.analysis_result = (fingerprint, result)
        except (ProviderError, ConfigurationError, ValueError, sqlite3.Error, OSError) as error:
            st.error(workspace.failure_message(error))
        if live:
            st.caption(f"Ledger after submission · {workspace.attempts_used()} / 8 attempts")
    saved = st.session_state.get("analysis_result")
    if saved and saved[0] == fingerprint:
        st.divider()
        display_result(saved[1])


def batch(store, records, settings, budget):
    st.write("Offline fixtures · Sequential processing · No Groq requests")
    st.caption(f"Upload UTF-8 CSV or JSONL with a report field and optional id. Maximum {settings.MAX_BATCH_SIZE} rows and 1 MB.")
    examples = list(samples().values())
    sample_rows = [examples[0], examples[1], examples[-1], examples[0]][:settings.MAX_BATCH_SIZE]
    sample_data = jsonl_text([{"id": r["id"], "report": r["report"], "synthetic": True} for r in sample_rows])
    st.download_button("Download sample JSONL", sample_data, "synthetic-batch.jsonl", on_click="ignore")
    upload = st.file_uploader("Incident file", type=["csv", "jsonl"], max_upload_size=1)
    use_sample = st.checkbox("Use the sample batch", value=upload is None, key="sample_batch")
    if not upload and not use_sample:
        st.info("Upload a file or choose the sample batch.")
        return
    try:
        rows = sample_rows if use_sample else read_upload(upload.name, upload.getvalue(), settings.MAX_BATCH_SIZE)
    except (ValueError, UnicodeError):
        st.error("Use a UTF-8 CSV or JSONL file with a report field and a valid row count.")
        return
    preview = []
    for index, row in enumerate(rows, 1):
        try:
            text = normalize(row.get("report") if isinstance(row, dict) else None)
            status = "Valid" if text in {r["report"] for r in examples} else "Unsupported offline"
        except ValueError:
            text, status = "", "Invalid"
        preview.append({"Row": index, "Report": text[:180], "Validation": status})
    table(preview)
    use_e5 = st.checkbox("Check duplicate candidates", value=True, key="batch_e5")
    key = (jsonl_text(rows), use_e5)
    if st.button("Process batch", type="primary"):
        st.session_state.pop("batch_result", None)
        with st.spinner("Processing rows sequentially…"):
            results = process(rows, FixtureProvider(), settings=settings, store=store, embedder=embeddings(use_e5))
        st.session_state.batch_result = (key, results)
    saved = st.session_state.get("batch_result")
    if not saved or saved[0] != key:
        return
    results = saved[1]
    summary = summarize(results)
    metrics(("Successful", summary["status"].get("success", 0)), ("Failed", summary["status"].get("failed", 0)),
            ("Exact hits", summary["exact_hits"]), ("Duplicate suggestions", summary["duplicate_suggestions"]))
    table([{"Row": r["row"], "Status": r["status"], "Language": r.get("language", "Unknown"),
            "Model route": r.get("routed_model", "—"), "Review": r.get("metadata", {}).get("human_review_status", "—"),
            "Error": r.get("error", "—")} for r in results])
    st.bar_chart(pd.DataFrame({"Language": list(summary["languages"]), "Reports": list(summary["languages"].values())}),
                 x="Language", y="Reports", color="#48D5C7", height=220)
    st.download_button("Export results", jsonl_text(results), "incident-results.jsonl", on_click="ignore")


def registry(store, records, settings, budget):
    if not records:
        st.info("No incidents stored. Analyze a synthetic report to create a record.")
        return
    columns = st.columns([2, 1, 1])
    query = columns[0].text_input("Search reports, IDs or locations").strip().casefold()
    disaster = columns[1].selectbox("Disaster", ["All"] + sorted({r["result"].extraction.disaster_type.value for r in records}))
    language = columns[2].selectbox("Language", ["All"] + sorted({r["result"].metadata.detected_language for r in records}))
    filtered = []
    for row in records:
        result = row["result"]
        if disaster != "All" and disaster != result.extraction.disaster_type.value:
            continue
        if language != "All" and language != result.metadata.detected_language:
            continue
        if query and query not in (row["report"] + " " + str(result.metadata.incident_id)).casefold():
            continue
        filtered.append(row)
    if not filtered:
        st.info("No matching records.")
        return
    table(workspace.registry_rows(filtered))
    choices = {str(row["result"].metadata.incident_id): row for row in filtered}
    identifier = st.selectbox("Incident detail", list(choices))
    row = choices[identifier]
    with st.expander("Source report"):
        st.text(row["report"])
    display_result(row["result"], row["review"])
    st.subheader("Human review")
    st.caption("Review decisions stay with this incident. They do not merge records or change the cached extraction.")
    states = ["pending", "reviewed", "needs_correction"]
    with st.form(f"review_{identifier}"):
        status = st.selectbox("Review status", states, index=states.index(row["review"]),
                              format_func=lambda state: state.replace("_", " ").title())
        notes = st.text_area("Review notes", row["notes"], max_chars=2000)
        saved = st.form_submit_button("Save review", type="primary")
    if saved:
        try:
            store.review(identifier, status, notes)
            st.session_state["saved_review"] = identifier
            st.rerun()
        except (ValueError, sqlite3.Error):
            st.error("Unable to save the local review.")
    if st.session_state.pop("saved_review", None) == identifier:
        st.success("Review saved.")


def evaluation(store, records, settings, budget):
    cases = list(held_out().values())
    metrics(("Held-out records", len(cases)), ("Distinct reports", len({c["report"] for c in cases})),
            ("Development fixtures", len(samples())), ("Live cases", "2 / 30"))
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Held-out languages")
        data = pd.DataFrame(cases).groupby("language").size().reset_index(name="Records")
        st.bar_chart(data, x="language", y="Records", color="#48D5C7", height=235)
    with right:
        st.subheader("Live observations")
        st.caption("Two synthetic cases · Phase 3 · Not an estimate of model accuracy")
        table([{"Case": "Malayalam · GPT-OSS 120B", "Result": "6/8 fields · 7/7 quotes", "Tokens": "1,624", "Latency": "1,625 ms"},
               {"Case": "Negation · GPT-OSS 20B", "Result": "HTTP 400 · json_validate_failed", "Tokens": "Unavailable", "Latency": "703 ms"}])
        st.write("The Malayalam place form and humanitarian label differed from the reference. The English request returned no extraction.")
    st.subheader("Fixture regression")
    st.caption("Hand-labelled development examples measure pipeline consistency only.")
    scores = workspace.regression()
    table([{"Check": label, "Matched": f"{score['correct']} / {score['n']}"} for label, score in [
        ("Valid JSON", scores["json_validity"]), ("Pydantic schema", scores["schema_validity"]),
        ("Disaster labels", scores["disaster"]["accuracy"]),
        ("Humanitarian labels", scores["humanitarian"]["accuracy"]),
        ("Annotated fields", scores["all_fields"]), ("Missing values", scores["missing_values"]),
        ("Evidence without warnings", scores["evidence_without_warnings"]),
        ("Negation fixture", scores["negation"]), ("Injection fixture", scores["injection"]) ]])
    with st.expander("Per-language and field-level metrics"):
        st.json({"languages": scores["languages"], "fields": scores["field_matches"]})
    st.subheader("Embedding similarity")
    st.caption("Measured E5-small CPU cosine scores · Seven synthetic pairs · Semantic reuse disabled")
    pairs = {"English paraphrase": 0.969841, "Malayalam paraphrase": 0.967207,
             "English–Malayalam": 0.870659, "Different locations": 0.926949,
             "Different counts": 0.983170, "Negated damage": 0.967110, "Unrelated": 0.813301}
    st.bar_chart(pd.DataFrame({"Pair": list(pairs), "Cosine": list(pairs.values())}),
                 x="Pair", y="Cosine", color="#6AA7FF", horizontal=True, height=275)
    st.caption("Different counts scored higher than the paraphrases. Similarity cannot establish factual equivalence.")


def monitoring(store, records, settings, budget):
    metrics(("Cumulative attempts", budget["used"]), ("Remaining of eight", budget["remaining"]),
            ("Configured ceiling", budget["configured"]), ("Authorized now", budget["available"]))
    st.caption("Default live budget · 0. The persistent ledger counts attempts, including failed requests.")
    meta = [r["result"].metadata for r in records]
    metrics(("Exact cache hits", sum(m.cache.hit == "exact" for m in meta)),
            ("Semantic candidates", sum(m.cache.similarity is not None for m in meta)),
            ("Duplicate suggestions", sum(m.duplicate_count for m in meta)))
    st.caption("Semantic candidates are never reused. The statistics tool is mock-tested only.")
    st.subheader("Runtime configuration")
    try:
        identity = embedding_resource().identity
    except (ValueError, OSError):
        identity = "Local snapshot unavailable"
    st.write(f"Prompt {VERSION} · Schema {SCHEMA_VERSION}")
    st.text(identity)
    st.subheader("Stored processing history")
    if meta:
        table([{"Source": m.source, "Route": m.routed_model, "Reason": m.routing_reason,
                "Tokens": m.total_tokens if m.total_tokens is not None else "Unavailable",
                "Latency (ms)": m.latency_ms, "Cache": m.cache.hit,
                "Candidates": m.duplicate_count} for m in meta])
    else:
        st.info("No processing history in this registry.")
    st.subheader("Provider failures")
    errors = store.failures()
    if errors:
        table([{"Category": category, "Model": model, "Latency (ms)": elapsed, "Time (UTC)": timestamp}
               for category, model, elapsed, timestamp in errors])
    else:
        st.caption("No failures recorded by this workspace.")
    st.caption("Historical verification · Three earlier requests returned HTTP 400. The ledger stores counts only; earlier runs are documented separately.")
