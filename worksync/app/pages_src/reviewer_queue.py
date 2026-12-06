"""Reviewer Queue — where escalated cases are actually worked.

Every other page in this app is read-only. This one is the exception, and
it is the only place in the project where a human changes an outcome. That
makes it the page with real governance weight, so three things are true of
it by design:

1. **The queue is derived from the audit log, never stored.** See
   `core.review` for why. Nothing here keeps its own idea of which cases
   are outstanding.
2. **A review is appended, not applied.** The Manager's original decision
   stays in the log untouched; the review is a new hash-chained entry
   beside it.
3. **Nothing is silently cached.** The queue is re-read from disk on every
   run, because a stale queue means two people action the same case.
"""

from __future__ import annotations

import streamlit as st

from worksync.app import design
from worksync.app.pipeline import (
    VERTICALS,
    pending_across_verticals,
    split_pending_by_who_acts,
    reconstruct_case_result,
    get_context,
    read_only,
    review_queue,
)
from worksync.core.review import MIN_OVERRIDE_RATIONALE_CHARS, MIN_RATIONALE_CHARS
from worksync.core.schemas.models import DecisionOutcome


def _risk_text(item) -> str:
    return "—" if item.risk_probability is None else f"{item.risk_probability:.1%}"


def _render_detail(vertical_key: str, item) -> None:
    """Everything the reviewer needs to judge one case, read back out of the
    audit log rather than recomputed — so what is shown is what was logged."""
    context = get_context(vertical_key)

    if item.input_untrusted:
        # Shown first and loudly. When the input guard fired, the risk score
        # below is an extrapolation, and a reviewer who reads the number
        # before that caveat has already been misled.
        st.markdown(
            design.badge("INPUT OUTSIDE TRAINING RANGE — SCORE IS AN EXTRAPOLATION", "critical"),
            unsafe_allow_html=True,
        )
        for finding in item.input_findings:
            st.caption(f"`{finding['feature']}` — {finding['detail']}")

    design.kpi_row(
        [
            ("Risk score", _risk_text(item), None, None),
            ("Confidence", item.confidence_band or "—", None,
             design.CRITICAL if item.input_untrusted else None),
            ("Hard flags", str(len(item.hard_flags)), None,
             design.CRITICAL if item.has_hard_flag else None),
            ("Escalated", item.escalated_at.strftime("%Y-%m-%d %H:%M"), None, None),
        ]
    )

    if item.reason_codes:
        st.markdown("**Why the Manager escalated**")
        st.markdown(
            " ".join(
                design.badge(
                    code,
                    "critical" if code.startswith("HARD_FLAG") else
                    "warning" if code.startswith("SOFT_FLAG") else "accent",
                )
                for code in item.reason_codes
            ),
            unsafe_allow_html=True,
        )

    result = reconstruct_case_result(context.audit, item.case_id)
    if result is None:
        st.caption("No complete agent trace for this case, so no further detail is available.")
        return

    left, right = st.columns(2)
    with left:
        st.markdown("**Top model attributions**")
        for attribution in result.risk.top_attributions[:5]:
            direction = "↑" if attribution.contribution > 0 else "↓"
            st.caption(
                f"{direction} `{attribution.feature}` "
                f"({attribution.contribution:+.4f})"
            )
    with right:
        st.markdown("**Compliance flags**")
        if not result.compliance.flags:
            st.caption("None triggered.")
        for flag in result.compliance.flags:
            kind = design.SEVERITY_KIND.get(flag.severity.value, "neutral")
            st.markdown(
                design.badge(f"{flag.severity.value.upper()} · {flag.rule_id}", kind),
                unsafe_allow_html=True,
            )
            st.caption(f"{flag.description} — _{flag.source_regulation}_")


def _render_form(vertical_key: str, item) -> None:
    hard = item.hard_flags
    minimum = MIN_OVERRIDE_RATIONALE_CHARS if hard else MIN_RATIONALE_CHARS
    locked = read_only()

    if locked:
        st.info(
            "**Read-only instance.** The form below is shown but disabled. This "
            "app has no login, so `reviewed_by` would be an unverified claim and "
            "anyone with the URL could sign off escalated cases — including "
            "overriding hard compliance flags. Run it locally to work the queue."
        )

    if hard:
        st.markdown(
            design.badge(
                f"APPROVING OVERRIDES HARD FLAG(S): {', '.join(hard)}", "critical"
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "The system does not prevent this — clearing a false positive is what "
            "escalation is for, and a block would just be worked around outside the "
            "audit trail. It records the override explicitly instead, and asks for "
            f"at least {MIN_OVERRIDE_RATIONALE_CHARS} characters of justification."
        )

    with st.form(f"review-{item.case_id}", clear_on_submit=False):
        outcome_label = st.radio(
            "Decision",
            options=["Approve", "Reject"],
            horizontal=True,
            key=f"rq-outcome-{item.case_id}",
            disabled=locked,
        )
        reviewed_by = st.text_input(
            "Reviewer",
            key=f"rq-by-{item.case_id}",
            disabled=locked,
            placeholder="Your name",
            help=(
                "Recorded as an attestation, not an authenticated identity — this "
                "app has no login. Real separation of duties needs authentication."
            ),
        )
        rationale = st.text_area(
            "Rationale",
            key=f"rq-why-{item.case_id}",
            disabled=locked,
            placeholder="What did you check, and what did you conclude?",
            help=(
                f"At least {minimum} characters. This is the only part of the record "
                "a regulator cannot reconstruct from the data."
            ),
        )
        submitted = st.form_submit_button("Record decision", type="primary", disabled=locked)

    if not submitted or locked:
        return

    outcome = DecisionOutcome.APPROVE if outcome_label == "Approve" else DecisionOutcome.REJECT
    try:
        decision = review_queue(vertical_key).record(
            case_id=item.case_id,
            outcome=outcome,
            rationale=rationale,
            reviewed_by=reviewed_by,
        )
    except (ValueError, KeyError) as exc:
        # `core.review` raises ValueError with a readable message for every
        # "you did it wrong" case, so this is shown directly.
        st.error(str(exc).strip("'"))
        return

    st.success(
        f"Recorded: **{decision.outcome.value}** on `{decision.case_id}` "
        f"by {decision.reviewed_by}. Appended to the audit chain."
    )
    st.rerun()


def _render_history(vertical_keys: list[str]) -> None:
    rows = []
    for key in vertical_keys:
        try:
            reviews = review_queue(key).reviews()
        except FileNotFoundError:
            continue
        rows.extend((key, r) for r in reviews)
    rows.sort(key=lambda pair: pair[1].reviewed_at, reverse=True)

    if not rows:
        st.caption(
            "No cases reviewed yet. Decisions recorded here are appended to the "
            "same hash-chained audit log as the agents' own entries."
        )
        return

    overrides = sum(1 for _k, r in rows if r.overrode_hard_flags)
    design.kpi_row(
        [
            ("Reviews recorded", str(len(rows)), None, None),
            ("Hard-flag overrides", str(overrides), None,
             design.CRITICAL if overrides else None),
            ("Approved", str(sum(1 for _k, r in rows if r.outcome == DecisionOutcome.APPROVE)), None, None),
            ("Rejected", str(sum(1 for _k, r in rows if r.outcome == DecisionOutcome.REJECT)), None, None),
        ]
    )

    for key, review in rows[:25]:
        with st.expander(
            f"{review.reviewed_at.strftime('%Y-%m-%d %H:%M')} · "
            f"{VERTICALS[key]().label} · {review.case_id} · "
            f"{review.outcome.value.upper()}"
            + (" · OVERRIDE" if review.overrode_hard_flags else "")
        ):
            if review.overrode_hard_flags:
                st.markdown(
                    design.badge(
                        f"OVERRODE: {', '.join(review.overrode_hard_flags)}", "critical"
                    ),
                    unsafe_allow_html=True,
                )
            st.markdown(f"**{review.reviewed_by}** — {review.rationale}")
            st.caption(
                f"The Manager had escalated this case "
                f"({', '.join(review.original_reason_codes) or 'no reason codes'}); "
                f"the original decision remains in the log unchanged."
            )


def render() -> None:
    design.page_header(
        "Governance / Reviewer Queue",
        "Reviewer Queue",
        "Escalated cases awaiting a human decision. Every control in this system ends "
        "in an escalation; this is where those escalations are resolved.",
    )

    selected = st.multiselect(
        "Verticals",
        options=list(VERTICALS.keys()),
        default=list(VERTICALS.keys()),
        format_func=lambda k: VERTICALS[k]().label,
    )
    if not selected:
        st.info("Select at least one vertical.")
        return

    # Split before counting anything. Cases held up by a hard rule that only
    # the customer can satisfy — a credit-limit increase nobody has asked
    # for — are finished assessments, not work for a reviewer. Leaving them
    # in made this queue read as 45 outstanding when 22 were actionable, and
    # buried those 22 among them. See pipeline.CUSTOMER_ACTION_RULES.
    for_reviewer, for_customer = split_pending_by_who_acts(pending_across_verticals(selected))

    hard_flagged = sum(1 for _k, i in for_reviewer if i.has_hard_flag)
    untrusted = sum(1 for _k, i in for_reviewer if i.input_untrusted)
    oldest = min((i.escalated_at for _k, i in for_reviewer), default=None)

    design.kpi_row(
        [
            (
                "Awaiting review",
                str(len(for_reviewer)),
                "a reviewer can action",
                design.WARNING if for_reviewer else design.SUCCESS,
            ),
            (
                "Pending customer request",
                str(len(for_customer)),
                "not reviewer-actionable",
                design.WARNING if for_customer else None,
            ),
            ("With hard flags", str(hard_flagged), None, design.CRITICAL if hard_flagged else None),
            ("Untrusted input", str(untrusted), None, design.CRITICAL if untrusted else None),
            ("Oldest", oldest.strftime("%Y-%m-%d") if oldest else "—", None, None),
        ]
    )

    if not for_reviewer and not for_customer:
        st.markdown(design.badge("✓ QUEUE CLEAR — no escalations outstanding", "success"), unsafe_allow_html=True)
        design.section_title("Reviewed")
        _render_history(selected)
        return

    options = ["All", "Hard flags only", "Untrusted input only"]
    if for_customer:
        options.append("Pending customer request")
    filter_choice = st.radio(
        "Show",
        options=options,
        horizontal=True,
        help=(
            "The first three views cover escalations a reviewer can resolve. "
            "'Pending customer request' holds assessed cases waiting on the "
            "customer — a credit-limit increase cannot be applied until the "
            "cardholder asks for it, so no decision here would be valid."
        ),
    )

    if filter_choice == "Pending customer request":
        queue = for_customer
    elif filter_choice == "Hard flags only":
        queue = [(k, i) for k, i in for_reviewer if i.has_hard_flag]
    elif filter_choice == "Untrusted input only":
        queue = [(k, i) for k, i in for_reviewer if i.input_untrusted]
    else:
        queue = for_reviewer

    if filter_choice == "Pending customer request":
        st.info(
            "These assessments are complete and the recommendation stands. What is "
            "missing is the customer's explicit request, which RBI (Digital Lending) "
            "Directions, 2025 para 7(ii) requires on record before any credit-limit "
            "increase. Nothing a reviewer records here can substitute for it."
        )
    elif not queue and for_customer:
        st.markdown(
            design.badge("✓ NOTHING AWAITING A REVIEWER", "success"), unsafe_allow_html=True
        )
        st.caption(
            f"{len(for_customer)} case(s) remain pending the customer's own request — "
            f"see the 'Pending customer request' view."
        )

    order = st.radio(
        "Order",
        options=["Highest risk first", "Oldest first"],
        horizontal=True,
        help=(
            "Risk-first matches the project's stated intent — the credit-limit "
            "vertical's score exists to rank this queue. It can starve low-scoring "
            "cases indefinitely, which is why the alternative is offered rather "
            "than assumed away."
        ),
    )
    if order == "Oldest first":
        queue = sorted(queue, key=lambda pair: pair[1].escalated_at)

    if not queue:
        st.info("No cases match that filter.")
        return

    design.section_title(f"Pending ({len(queue)})")
    st.dataframe(
        [
            {
                "case": i.case_id,
                "vertical": VERTICALS[k]().label,
                "risk": _risk_text(i),
                "confidence": i.confidence_band or "—",
                "hard flags": ", ".join(i.hard_flags) or "—",
                "escalated": i.escalated_at.strftime("%Y-%m-%d %H:%M"),
            }
            for k, i in queue
        ],
        hide_index=True,
        width="stretch",
    )

    design.section_title("Review a case")
    lookup = {f"{i.case_id} · {VERTICALS[k]().label}": (k, i) for k, i in queue}
    chosen = st.selectbox("Case", options=list(lookup.keys()))
    vertical_key, item = lookup[chosen]

    _render_detail(vertical_key, item)
    _render_form(vertical_key, item)

    design.section_title("Reviewed")
    _render_history(selected)
