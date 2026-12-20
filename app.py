"""Streamlit multi-role web portal for the Disaster Management AI Agent."""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st
import streamlit.components.v1 as components

from auth import (
    authenticate,
    create_user,
    ensure_default_admin,
    list_users,
    reset_user_password,
    set_user_active,
    update_user_station,
)
from aws_s3 import (
    get_presigned_download_url,
    get_s3_status,
    list_s3_objects,
    upload_database_backup,
    upload_dispatch_manifest,
)
from aws_sns import get_sns_status
from config import (
    DEFAULT_ADMIN_USERNAME,
    DEFAULT_DB_PATH,
)
from db import init_db
from llm import get_default_extractor, get_llm_status
from map_view import build_map_data, render_map_html
from operations import (
    approve_allocation,
    confirm_delivery,
    create_allocation,
    create_request,
    dispatch_allocation,
    get_inventory,
    get_pending_requests,
    get_request_details,
    get_transaction_history,
    list_allocations,
    list_resources,
    list_warehouses,
    register_resource,
    register_warehouse,
    reject_allocation,
    update_inventory,
)
from rbac import (
    ROLE_ADMIN,
    ROLE_LABELS,
    ROLE_SUPPLY_STATION_OFFICER,
    ROLE_WAREHOUSE_OFFICER,
    has_permission,
)
from recommender import recommend_allocations
from routing import (
    clear_non_manual_distances,
    delete_cached_distance,
    geocode_location,
    get_or_fetch_road_distance,
    get_routing_status,
    list_road_distances,
    list_supply_stations,
    set_manual_distance,
    update_warehouse_coordinates,
    upsert_supply_station,
)
from workflows import process_turn

st.set_page_config(
    page_title="Disaster Management Portal",
    page_icon="🛟",
    layout="wide",
)


def _same_station(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    return a.strip().casefold() == b.strip().casefold()


def _bootstrap_db() -> bool:
    init_db(DEFAULT_DB_PATH)
    return ensure_default_admin(DEFAULT_DB_PATH)


@st.cache_resource
def _get_extractor():
    return get_default_extractor()


def _logout() -> None:
    for key in (
        "user",
        "chat_messages",
        "chat_draft",
        "pending_recommendation",
    ):
        st.session_state.pop(key, None)


def _render_login(created_default_admin: bool) -> None:
    col_l, col_m, col_r = st.columns([1, 1.4, 1])
    with col_m:
        st.title("🛟 Disaster Management Portal")
        st.caption("Role-separated portal for Admins, Warehouse Officers, and Supply Station Officers.")

        if created_default_admin:
            st.info(
                f"Initial admin account created with username `{DEFAULT_ADMIN_USERNAME}`. "
                "Please change its password after signing in (or set `ADMIN_USERNAME` / `ADMIN_PASSWORD` in `.env`)."
            )

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True, type="primary")

        if submitted:
            user = authenticate(username, password, db_path=DEFAULT_DB_PATH)
            if user is None:
                st.error("Invalid username or password, or account is inactive.")
            else:
                st.session_state["user"] = user
                st.session_state["chat_messages"] = []
                st.session_state["chat_draft"] = None
                st.rerun()

        st.divider()
        st.caption(
            "**Roles:** Admin (account management only) • "
            "Warehouse Officer (all warehouses, restocking, allocation recommendations & approvals) • "
            "Supply Station Officer (assigned station requests & final delivery confirmation)"
        )


def _render_sidebar(user: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown(f"### {user['full_name']}")
        st.caption(f"@{user['username']}")
        st.info(f"**Role:** {ROLE_LABELS.get(user['role'], user['role'])}")
        if user.get("station_name"):
            st_loc = f" — {user['station_location']}" if user.get("station_location") else ""
            st.success(f"**Station:** {user['station_name']}{st_loc}")

        if user["role"] != ROLE_ADMIN:
            llm_info = get_llm_status()
            if llm_info["configured"]:
                st.caption(f"AI: `{llm_info['provider']}` (`{llm_info['model']}`)")
            else:
                st.warning(f"{llm_info['message']} Forms & alerts still work.")

        if user["role"] == ROLE_WAREHOUSE_OFFICER:
            rs = get_routing_status()
            if rs["configured"]:
                st.caption(f"Routing API: `{rs['provider']}`")
            else:
                st.caption("Routing API: not configured (manual km mode)")

        if st.button("Log out", use_container_width=True):
            _logout()
            st.rerun()


def _render_chat_panel(
    user: dict[str, Any],
    quick_prompts: list[str],
    placeholder: str,
) -> None:
    llm_info = get_llm_status()
    if not llm_info["configured"]:
        st.warning(f"{llm_info['message']} Restart Streamlit after updating `.env`.")
        return

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_draft" not in st.session_state:
        st.session_state["chat_draft"] = None

    if quick_prompts:
        cols = st.columns(len(quick_prompts))
        triggered_prompt: Optional[str] = None
        for col, label in zip(cols, quick_prompts):
            if col.button(label, key=f"qp_{user['role']}_{label}", use_container_width=True):
                triggered_prompt = label
    else:
        triggered_prompt = None

    draft = st.session_state.get("chat_draft")
    if draft:
        c1, c2 = st.columns([4, 1])
        c1.caption(f"Active draft: `{draft['intent']}` ({draft['status']})")
        if c2.button("Cancel draft", key=f"cancel_draft_{user['role']}", use_container_width=True):
            triggered_prompt = "cancel"

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed = st.chat_input(placeholder)
    prompt = triggered_prompt or typed
    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        try:
            extractor = _get_extractor()
            reply, new_draft = process_turn(
                user_message=prompt,
                draft=st.session_state.get("chat_draft"),
                extractor=extractor,
                db_path=DEFAULT_DB_PATH,
                user=user,
            )
            st.session_state["chat_draft"] = new_draft
        except Exception as exc:
            reply = f"Error processing message: {exc}"
        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
        st.rerun()


# ============================================================
# ADMIN PORTAL
# ============================================================


def _render_admin_dashboard(user: dict[str, Any]) -> None:
    st.title("Admin Portal — Account Management")
    st.caption(
        "Admins manage Warehouse Officer and Supply Station Officer accounts only. "
        "Operational actions (requests, restocking, allocations, deliveries) are restricted to officers."
    )

    users_res = list_users(user["role"], db_path=DEFAULT_DB_PATH)
    users = users_res.get("users", [])
    wh_count = sum(1 for u in users if u["role"] == ROLE_WAREHOUSE_OFFICER and u["is_active"])
    st_count = sum(1 for u in users if u["role"] == ROLE_SUPPLY_STATION_OFFICER and u["is_active"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Accounts", len(users))
    m2.metric("Active Warehouse Officers", wh_count)
    m3.metric("Active Supply Station Officers", st_count)

    tab_create, tab_manage = st.tabs(["Create Officer Account", "All Accounts"])

    with tab_create:
        st.subheader("Create Officer Account")
        role_choice = st.selectbox(
            "Role",
            options=[ROLE_WAREHOUSE_OFFICER, ROLE_SUPPLY_STATION_OFFICER],
            format_func=lambda r: ROLE_LABELS[r],
        )
        with st.form("create_user_form", clear_on_submit=True):
            full_name = st.text_input("Full name")
            username = st.text_input("Username (min 3 chars, no spaces)")
            password = st.text_input("Temporary password (min 6 chars)", type="password")
            station_name = ""
            station_location = ""
            if role_choice == ROLE_SUPPLY_STATION_OFFICER:
                station_name = st.text_input(
                    "Assigned supply station name",
                    placeholder="e.g. Versamedi Relief Camp",
                    help="Unique name for this supply station (requests are linked to this station).",
                )
                station_location = st.text_input(
                    "Supply station location (city / district / state)",
                    placeholder="e.g. Versamedi, Kutch, Gujarat",
                    help="Used for road-distance calculation and OpenStreetMap geocoding.",
                )
            else:
                st.caption("Warehouse officers coordinate all warehouses under their command.")

            submitted = st.form_submit_button("Create Account", type="primary")
            if submitted:
                res = create_user(
                    actor_role=user["role"],
                    username=username,
                    full_name=full_name,
                    password=password,
                    role=role_choice,
                    station_name=station_name or None,
                    station_location=station_location or None,
                    db_path=DEFAULT_DB_PATH,
                )
                if res["success"]:
                    st.success(res["message"])
                    st.rerun()
                else:
                    st.error(res["message"])

    with tab_manage:
        st.subheader("Manage Existing Accounts")
        if not users:
            st.info("No users found.")
        else:
            st.dataframe(
                [
                    {
                        "ID": u["user_id"],
                        "Username": u["username"],
                        "Full Name": u["full_name"],
                        "Role": ROLE_LABELS.get(u["role"], u["role"]),
                        "Station": u["station_name"] or "All Warehouses / N/A",
                        "Station Location": u.get("station_location") or ("—" if u["role"] != ROLE_SUPPLY_STATION_OFFICER else "(not set)"),
                        "Active": "Yes" if u["is_active"] else "No",
                        "Created": u["created_at"],
                    }
                    for u in users
                ],
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Account Actions")
            for u in users:
                title = f"{u['full_name']} (@{u['username']}) — {ROLE_LABELS.get(u['role'], u['role'])}"
                if not u["is_active"]:
                    title += " [INACTIVE]"
                with st.expander(title):
                    c1, c2 = st.columns(2)
                    with c1:
                        if u["user_id"] != user["user_id"]:
                            btn_label = "Deactivate Account" if u["is_active"] else "Activate Account"
                            if st.button(btn_label, key=f"toggle_{u['user_id']}"):
                                res = set_user_active(
                                    actor_role=user["role"],
                                    actor_user_id=user["user_id"],
                                    target_user_id=u["user_id"],
                                    is_active=not u["is_active"],
                                    db_path=DEFAULT_DB_PATH,
                                )
                                if res["success"]:
                                    st.success(res["message"])
                                    st.rerun()
                                else:
                                    st.error(res["message"])
                        else:
                            st.caption("Current logged-in admin account.")

                    with c2:
                        with st.form(f"pw_form_{u['user_id']}", clear_on_submit=True):
                            new_pw = st.text_input("New password", type="password", key=f"pw_{u['user_id']}")
                            if st.form_submit_button("Reset Password"):
                                res = reset_user_password(
                                    actor_role=user["role"],
                                    target_user_id=u["user_id"],
                                    new_password=new_pw,
                                    db_path=DEFAULT_DB_PATH,
                                )
                                if res["success"]:
                                    st.success(res["message"])
                                else:
                                    st.error(res["message"])

                    if u["role"] == ROLE_SUPPLY_STATION_OFFICER:
                        with st.form(f"st_form_{u['user_id']}"):
                            new_station = st.text_input(
                                "Assigned station",
                                value=u["station_name"] or "",
                                key=f"st_{u['user_id']}",
                            )
                            new_station_loc = st.text_input(
                                "Station location (city / address for routing)",
                                value=u.get("station_location") or "",
                                key=f"stloc_{u['user_id']}",
                            )
                            if st.form_submit_button("Update Station & Location"):
                                res = update_user_station(
                                    actor_role=user["role"],
                                    target_user_id=u["user_id"],
                                    station_name=new_station,
                                    station_location=new_station_loc,
                                    db_path=DEFAULT_DB_PATH,
                                )
                                if res["success"]:
                                    st.success(res["message"])
                                    st.rerun()
                                else:
                                    st.error(res["message"])


# ============================================================
# WAREHOUSE OFFICER PORTAL
# ============================================================


def _render_warehouse_dashboard(user: dict[str, Any]) -> None:
    st.title("Warehouse Officer Portal")
    st.caption(
        "Manage all warehouses, restock inventory, review supply station request alerts, "
        "and accept AI allocation recommendations. Request creation & final delivery confirmation "
        "are reserved for Supply Station Officers."
    )

    pending_reqs = get_pending_requests(DEFAULT_DB_PATH).get("requests", [])
    allocs = list_allocations(db_path=DEFAULT_DB_PATH).get("allocations", [])
    warehouses = list_warehouses(DEFAULT_DB_PATH).get("warehouses", [])
    resources = list_resources(DEFAULT_DB_PATH).get("resources", [])

    proposed_count = sum(1 for a in allocs if a["status"] == "proposed")
    approved_count = sum(1 for a in allocs if a["status"] == "approved")
    critical_high = sum(1 for r in pending_reqs if r["priority"] in ("critical", "high"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pending Requests", len(pending_reqs), delta=f"{critical_high} critical/high" if critical_high else None)
    m2.metric("Proposed Allocations", proposed_count)
    m3.metric("Ready to Dispatch", approved_count)
    m4.metric("Warehouses", len(warehouses))

    if pending_reqs:
        st.warning(
            f"🔔 **{len(pending_reqs)} open request(s)** from supply stations need attention "
            f"({critical_high} critical/high priority)."
        )

    tab_alerts, tab_map, tab_ai, tab_ops, tab_routes, tab_aws, tab_tx = st.tabs(
        [
            "Request Alerts & Recommendations",
            "Live Map",
            "AI Assistant",
            "Warehouse Operations",
            "Distances & Routing",
            "AWS Cloud",
            "Transactions",
        ]
    )

    with tab_alerts:
        st.subheader("Incoming Supply Requests")
        if not pending_reqs:
            st.success("All supply station requests are fulfilled!")
        else:
            for req in pending_reqs:
                badge = req["priority"].upper()
                with st.expander(
                    f"[{badge}] {req['request_code']} — {req['location_name']} "
                    f"({req['people_affected']} people • status: {req['status']})",
                    expanded=req["priority"] in ("critical", "high"),
                ):
                    details = get_request_details(req["request_code"], DEFAULT_DB_PATH)
                    if details["success"]:
                        st.dataframe(
                            [
                                {
                                    "Item Code": i["item_code"],
                                    "Resource": f"{i['resource_code']} ({i['resource_name']})",
                                    "Required": f"{i['quantity_required']} {i['unit']}",
                                    "Delivered": f"{i['quantity_delivered']} {i['unit']}",
                                    "Remaining": f"{i['remaining']} {i['unit']}",
                                }
                                for i in details["items"]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )
                    if st.button(
                        f"Recommend Allocation for {req['request_code']}",
                        key=f"rec_{req['request_code']}",
                    ):
                        plan = recommend_allocations(req["request_code"], db_path=DEFAULT_DB_PATH)
                        st.session_state["pending_recommendation"] = {
                            "scope": req["request_code"],
                            "plan": plan,
                        }

            st.divider()
            if st.button("Recommend Allocations for All Open Requests", type="primary"):
                plan = recommend_allocations(db_path=DEFAULT_DB_PATH)
                st.session_state["pending_recommendation"] = {
                    "scope": "all open requests",
                    "plan": plan,
                }

        rec_state = st.session_state.get("pending_recommendation")
        if rec_state:
            plan = rec_state["plan"]
            recs = plan.get("recommendations", [])
            shortfalls = plan.get("shortfalls", [])
            routing_warnings = plan.get("routing_warnings", [])
            st.markdown(f"#### Recommendation Plan ({rec_state['scope']})")
            if routing_warnings:
                st.error(
                    "⚠️ **Road distance could not be verified for some warehouse/station pairs!** "
                    "Without road distances, the fallback ranks by stock and could pick a **farther** warehouse. "
                    "Please check the **Distances & Routing** tab (fix typos, set coordinates, or enter manual km)."
                )
                for w in routing_warnings:
                    st.caption(f"- {w}")
            if not recs:
                st.info("No new allocations recommended (requests may already be covered or stock is insufficient).")
            else:
                for idx, rec in enumerate(recs, start=1):
                    if rec.get("distance_km") is not None:
                        dur = (
                            f", ~{rec['duration_minutes']:.0f} min"
                            if rec.get("duration_minutes") is not None
                            else ""
                        )
                        dist_badge = f" — **{rec['distance_km']:.2f} km by road**{dur} (`{rec.get('distance_source') or 'cached'}`)"
                    else:
                        dist_badge = " — *road distance unavailable*"
                    st.markdown(
                        f"**{idx}. {rec['request_code']} ({rec['location_name']}, {rec['priority']})** "
                        f"← **{rec['warehouse_code']} ({rec['warehouse_name']})**{dist_badge}"
                    )
                    for item in rec["items"]:
                        st.write(
                            f"- `{item['item_code']}`: {item['resource_code']} ({item['resource_name']}) "
                            f"— **{item['quantity_allocated']} {item['unit']}**"
                        )
                    st.caption(rec["reason"])
            if shortfalls:
                st.error("Shortfalls (insufficient available stock):")
                for sf in shortfalls:
                    st.write(
                        f"- {sf['request_code']} ({sf['location_name']}): "
                        f"{sf['unfulfilled_quantity']} {sf['unit']} of {sf['resource_code']}"
                    )

            missing_any_distance = any(r.get("distance_km") is None for r in recs)
            allow_accept = True
            if recs and missing_any_distance:
                allow_accept = st.checkbox(
                    "I understand road distances are missing for one or more warehouses above — create these proposed allocations anyway.",
                    key="confirm_missing_dist_alloc",
                )

            c_acc, c_dis = st.columns(2)
            if recs and c_acc.button(
                "Accept & Create Proposed Allocation(s)",
                type="primary",
                disabled=not allow_accept,
            ):
                if not has_permission(user["role"], "create_allocation"):
                    st.error("Permission denied.")
                else:
                    created_msgs = []
                    err_msgs = []
                    for rec in recs:
                        res = create_allocation(
                            request_code=rec["request_code"],
                            warehouse_code=rec["warehouse_code"],
                            items=[
                                {
                                    "item_code": it["item_code"],
                                    "quantity_allocated": it["quantity_allocated"],
                                }
                                for it in rec["items"]
                            ],
                            notes=rec["notes"],
                            db_path=DEFAULT_DB_PATH,
                        )
                        if res["success"]:
                            created_msgs.append(f"{res['allocation_code']} (proposed)")
                        else:
                            err_msgs.append(res["message"])
                    st.session_state.pop("pending_recommendation", None)
                    if created_msgs:
                        st.success("Created: " + ", ".join(created_msgs))
                    if err_msgs:
                        st.error("Errors: " + "; ".join(err_msgs))
                    st.rerun()
            if c_dis.button("Discard Recommendation"):
                st.session_state.pop("pending_recommendation", None)
                st.rerun()

    with tab_map:
        st.subheader("Live Relief Operations Map")
        st.caption(
            "Warehouses are marked with a house icon, supply stations with priority-colored circles, "
            "and approved/dispatched allocations are drawn along real road routes (cached via OSRM)."
        )
        c_t1, c_t2 = st.columns(2)
        show_dispatched = c_t1.checkbox("Include dispatched routes (dashed green)", value=True)
        fetch_roads = c_t2.checkbox("Fetch missing road routes via OSRM", value=True)

        map_data = build_map_data(
            db_path=DEFAULT_DB_PATH,
            include_dispatched=show_dispatched,
            fetch_missing_routes=fetch_roads,
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Mapped Warehouses", len(map_data["warehouses"]))
        mc2.metric("Mapped Supply Stations", len(map_data["stations"]))
        mc3.metric("Active Routes Drawn", len(map_data["routes"]))

        if map_data["warehouses"] or map_data["stations"]:
            components.html(render_map_html(map_data, height=560), height=575, scrolling=False)
        else:
            st.info("No warehouses or supply stations have coordinates yet. Add them in **Distances & Routing**.")

        if map_data["missing_coords"]:
            with st.expander(f"Locations missing coordinates ({len(map_data['missing_coords'])})"):
                for item in map_data["missing_coords"]:
                    st.write(f"- {item}")

        if map_data["route_warnings"]:
            with st.expander(f"Route notes ({len(map_data['route_warnings'])})"):
                for warn in map_data["route_warnings"]:
                    st.warning(warn)

    with tab_ai:
        st.subheader("Warehouse AI Assistant")
        _render_chat_panel(
            user=user,
            quick_prompts=[
                "Show inventory",
                "Show pending requests",
                "Recommend allocations for all pending requests",
            ],
            placeholder="e.g. Restock WH02 with 500 water, or Recommend allocation for RQBD92",
        )

    with tab_ops:
        st.subheader("Current Inventory")
        inv_rows = get_inventory(db_path=DEFAULT_DB_PATH).get("inventory", [])
        if inv_rows:
            st.dataframe(
                [
                    {
                        "Warehouse": f"{i['warehouse_code']} ({i['warehouse_name']})",
                        "Resource": f"{i['resource_code']} ({i['resource_name']})",
                        "On Hand": f"{i['quantity_on_hand']} {i['unit']}",
                        "Reserved": f"{i['quantity_reserved']} {i['unit']}",
                        "Available": f"{i['available']} {i['unit']}",
                    }
                    for i in inv_rows
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No inventory records yet.")

        st.divider()
        st.subheader("Restock / Damage / Adjustment")
        if warehouses and resources:
            with st.form("inv_update_form", clear_on_submit=True):
                c1, c2, c3, c4 = st.columns(4)
                wh_code = c1.selectbox(
                    "Warehouse",
                    options=[w["warehouse_code"] for w in warehouses],
                    format_func=lambda code: next(
                        f"{w['warehouse_code']} ({w['warehouse_name']})" for w in warehouses if w["warehouse_code"] == code
                    ),
                )
                res_code = c2.selectbox(
                    "Resource",
                    options=[r["resource_code"] for r in resources],
                    format_func=lambda code: next(
                        f"{r['resource_code']} ({r['resource_name']})" for r in resources if r["resource_code"] == code
                    ),
                )
                tx_type = c3.selectbox("Type", options=["restock", "damage", "adjustment"])
                qty_val = c4.number_input("Quantity", value=100, step=10)
                notes = st.text_input("Notes (optional)")
                if st.form_submit_button("Update Inventory", type="primary"):
                    signed_qty = int(qty_val)
                    if tx_type == "damage" and signed_qty > 0:
                        signed_qty = -signed_qty
                    res = update_inventory(
                        warehouse_code=wh_code,
                        resource_code=res_code,
                        quantity_change=signed_qty,
                        transaction_type=tx_type,
                        notes=notes,
                        db_path=DEFAULT_DB_PATH,
                    )
                    if res["success"]:
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])
        else:
            st.info("Register at least one warehouse and resource type first.")

        st.divider()
        st.subheader("Allocations Lifecycle")
        if not allocs:
            st.info("No allocations yet.")
        else:
            for a in allocs:
                items_str = ", ".join(
                    f"{i['resource_code']}: {i['quantity_allocated']} {i['unit']}" for i in a["items"]
                )
                with st.expander(
                    f"{a['allocation_code']} [{a['status'].upper()}] — "
                    f"req {a['request_code']} ({a['location_name']}) ← {a['warehouse_code']} | {items_str}"
                ):
                    if a["notes"]:
                        st.caption(a["notes"])
                    if a["status"] == "proposed":
                        b1, b2 = st.columns(2)
                        if b1.button("Approve (Reserve Stock)", key=f"app_{a['allocation_code']}", type="primary"):
                            res = approve_allocation(a["allocation_code"], db_path=DEFAULT_DB_PATH)
                            if res["success"]:
                                st.success(res["message"])
                                st.rerun()
                            else:
                                st.error(res["message"])
                        if b2.button("Reject", key=f"rej_{a['allocation_code']}"):
                            res = reject_allocation(a["allocation_code"], db_path=DEFAULT_DB_PATH)
                            if res["success"]:
                                st.success(res["message"])
                                st.rerun()
                            else:
                                st.error(res["message"])
                    elif a["status"] == "approved":
                        if st.button("Dispatch from Warehouse", key=f"dsp_{a['allocation_code']}", type="primary"):
                            res = dispatch_allocation(a["allocation_code"], db_path=DEFAULT_DB_PATH)
                            if res["success"]:
                                st.success(res["message"])
                                st.rerun()
                            else:
                                st.error(res["message"])
                    elif a["status"] == "dispatched":
                        st.info("Awaiting final delivery confirmation from the Supply Station Officer.")

        st.divider()
        col_w, col_r = st.columns(2)
        with col_w:
            st.subheader("Register Warehouse")
            with st.form("reg_wh_form", clear_on_submit=True):
                w_name = st.text_input("Warehouse name")
                w_loc = st.text_input("Location")
                w_code = st.text_input("Custom code (optional, max 6 chars)")
                if st.form_submit_button("Register Warehouse"):
                    res = register_warehouse(
                        warehouse_name=w_name,
                        location=w_loc,
                        warehouse_code=w_code or None,
                        db_path=DEFAULT_DB_PATH,
                    )
                    if res["success"]:
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])

        with col_r:
            st.subheader("Register Resource Type")
            with st.form("reg_res_form", clear_on_submit=True):
                r_name = st.text_input("Resource name")
                r_unit = st.text_input("Unit (e.g. litres, packets, units)")
                r_code = st.text_input("Custom code (optional, max 6 chars)")
                r_desc = st.text_input("Description (optional)")
                if st.form_submit_button("Register Resource"):
                    res = register_resource(
                        resource_name=r_name,
                        unit=r_unit,
                        resource_code=r_code or None,
                        description=r_desc,
                        db_path=DEFAULT_DB_PATH,
                    )
                    if res["success"]:
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])

    with tab_routes:
        st.subheader("Road Distances & Routing Settings")
        rs = get_routing_status()
        if rs["configured"]:
            st.success(rs["message"])
        else:
            st.warning(rs["message"])

        stations = list_supply_stations(DEFAULT_DB_PATH).get("stations", [])
        cached_rows = list_road_distances(db_path=DEFAULT_DB_PATH).get("distances", [])

        st.markdown("#### Cached / Manual Road Distances")
        if cached_rows:
            st.dataframe(
                [
                    {
                        "Warehouse": d["warehouse_code"],
                        "Supply Station": d["station_name"],
                        "Road Distance (km)": d["distance_km"],
                        "Est. Time (min)": d["duration_minutes"] if d["duration_minutes"] is not None else "",
                        "Source": d["source"],
                        "Updated": d["updated_at"],
                    }
                    for d in cached_rows
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No road distances cached yet.")

        last_route_msg = st.session_state.pop("routing_last_result", None)
        if last_route_msg:
            if last_route_msg.get("ok"):
                st.success(last_route_msg["ok"])
            for warn in last_route_msg.get("warnings", []):
                st.error(warn)

        if warehouses and stations and rs["configured"]:
            c_comp, c_ref, c_clr = st.columns(3)
            if c_comp.button("Compute Missing Road Distances via API", type="primary"):
                ok_count = 0
                err_msgs: list[str] = []
                for w in warehouses:
                    if not w["is_active"]:
                        continue
                    for s in stations:
                        res = get_or_fetch_road_distance(
                            warehouse_code=w["warehouse_code"],
                            station_name=s["station_name"],
                            force_refresh=False,
                            db_path=DEFAULT_DB_PATH,
                        )
                        if res["success"]:
                            ok_count += 1
                        else:
                            err_msgs.append(res.get("error", "Unknown error"))
                st.session_state["routing_last_result"] = {
                    "ok": f"Available/computed distances: {ok_count}",
                    "warnings": err_msgs[:10],
                }
                st.rerun()
            if c_ref.button(f"Recompute All ({rs['provider']})"):
                ok_count = 0
                err_msgs = []
                for w in warehouses:
                    if not w["is_active"]:
                        continue
                    for s in stations:
                        res = get_or_fetch_road_distance(
                            warehouse_code=w["warehouse_code"],
                            station_name=s["station_name"],
                            force_refresh=True,
                            db_path=DEFAULT_DB_PATH,
                        )
                        if res["success"]:
                            ok_count += 1
                        else:
                            err_msgs.append(res.get("error", "Unknown error"))
                st.session_state["routing_last_result"] = {
                    "ok": f"Recomputed {ok_count} route(s) via {rs['provider']}.",
                    "warnings": err_msgs[:10],
                }
                st.rerun()
            if c_clr.button("Clear Cached API Distances"):
                clr = clear_non_manual_distances(DEFAULT_DB_PATH)
                st.session_state["routing_last_result"] = {"ok": clr["message"], "warnings": []}
                st.rerun()

        st.divider()
        col_m, col_d = st.columns([1.4, 1])
        with col_m:
            st.markdown("#### Set Manual Road Distance (km)")
            if warehouses:
                with st.form("manual_dist_form", clear_on_submit=True):
                    m_wh = st.selectbox(
                        "Warehouse",
                        options=[w["warehouse_code"] for w in warehouses],
                        format_func=lambda code: next(
                            f"{w['warehouse_code']} ({w['warehouse_name']})"
                            for w in warehouses
                            if w["warehouse_code"] == code
                        ),
                        key="manual_dist_wh",
                    )
                    station_names = [s["station_name"] for s in stations]
                    m_station_pick = st.selectbox(
                        "Supply station",
                        options=station_names + ["(Other — type below)"] if station_names else ["(Other — type below)"],
                        key="manual_dist_st_pick",
                    )
                    m_station_custom = st.text_input("Or enter station name", key="manual_dist_st_custom")
                    c_km, c_min = st.columns(2)
                    m_km = c_km.number_input("Road distance (km)", min_value=0.0, value=10.0, step=0.5)
                    m_min = c_min.number_input("Est. duration (min, optional)", min_value=0.0, value=0.0, step=1.0)
                    if st.form_submit_button("Save Manual Distance", type="primary"):
                        target_station = (
                            m_station_custom.strip()
                            if m_station_pick == "(Other — type below)"
                            else m_station_pick
                        )
                        res = set_manual_distance(
                            warehouse_code=m_wh,
                            station_name=target_station,
                            distance_km=float(m_km),
                            duration_minutes=float(m_min) if m_min > 0 else None,
                            db_path=DEFAULT_DB_PATH,
                        )
                        if res["success"]:
                            st.success(res["message"])
                            st.rerun()
                        else:
                            st.error(res["message"])
            else:
                st.info("Register a warehouse first.")

        with col_d:
            st.markdown("#### Delete Distance Entry")
            if cached_rows:
                options = [f"{d['warehouse_code']}::{d['station_name']}" for d in cached_rows]
                picked = st.selectbox(
                    "Entry",
                    options=options,
                    format_func=lambda s: s.replace("::", " ↔ "),
                    key="del_dist_pick",
                )
                if st.button("Delete Selected Distance"):
                    wh_k, st_k = picked.split("::", 1)
                    res = delete_cached_distance(wh_k, st_k, db_path=DEFAULT_DB_PATH)
                    if res["success"]:
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])
            else:
                st.caption("Nothing to delete.")

        st.divider()
        col_wc, col_sc = st.columns(2)
        with col_wc:
            st.markdown("#### Warehouse Coordinates (auto-geocoded if blank)")
            if warehouses:
                sel_wh = st.selectbox(
                    "Select warehouse",
                    options=[w["warehouse_code"] for w in warehouses],
                    format_func=lambda code: next(
                        f"{w['warehouse_code']} — {w['location']}"
                        for w in warehouses
                        if w["warehouse_code"] == code
                    ),
                    key="coord_wh_pick",
                )
                wh_obj = next(w for w in warehouses if w["warehouse_code"] == sel_wh)
                if st.button(f"Auto-lookup Coordinates for {sel_wh} (OpenStreetMap)", key=f"geo_wh_{sel_wh}"):
                    geo = geocode_location(wh_obj["location"])
                    if geo["success"]:
                        update_warehouse_coordinates(sel_wh, geo["latitude"], geo["longitude"], db_path=DEFAULT_DB_PATH)
                        if geo.get("warning"):
                            st.warning(geo["warning"])
                        else:
                            st.success(f"Found: {geo['display_name']} ({geo['latitude']}, {geo['longitude']})")
                        st.rerun()
                    else:
                        st.error(geo["error"])
                with st.form(f"wh_coord_form_{sel_wh}"):
                    w_loc_edit = st.text_input(
                        "Location / city text",
                        value=wh_obj["location"],
                        help="Fix typos (e.g. 'Ahmedabad, Gujarat') before clicking Auto-lookup.",
                    )
                    w_lat = st.text_input(
                        "Latitude",
                        value="" if wh_obj["latitude"] is None else str(wh_obj["latitude"]),
                    )
                    w_lon = st.text_input(
                        "Longitude",
                        value="" if wh_obj["longitude"] is None else str(wh_obj["longitude"]),
                    )
                    if st.form_submit_button("Save Warehouse Location & Coordinates"):
                        try:
                            lat_v = float(w_lat.strip()) if w_lat.strip() else None
                            lon_v = float(w_lon.strip()) if w_lon.strip() else None
                        except ValueError:
                            st.error("Latitude and longitude must be valid numbers.")
                        else:
                            res = update_warehouse_coordinates(
                                sel_wh,
                                lat_v,
                                lon_v,
                                location=w_loc_edit,
                                db_path=DEFAULT_DB_PATH,
                            )
                            if res["success"]:
                                st.success(res["message"])
                                st.rerun()
                            else:
                                st.error(res["message"])
            else:
                st.info("No warehouses registered.")

        with col_sc:
            st.markdown("#### Supply Stations (Location & Coordinates)")
            if stations:
                st.dataframe(
                    [
                        {
                            "Station Name": s["station_name"],
                            "Location": s.get("location") or "(not set)",
                            "Latitude": s["latitude"] if s["latitude"] is not None else "",
                            "Longitude": s["longitude"] if s["longitude"] is not None else "",
                        }
                        for s in stations
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            st_opts = [s["station_name"] for s in stations]
            sel_st = st.selectbox(
                "Select station",
                options=st_opts + ["(New station)"] if st_opts else ["(New station)"],
                key="coord_st_pick",
            )
            st_obj = (
                next((s for s in stations if s["station_name"] == sel_st), None)
                if sel_st != "(New station)"
                else None
            )
            if st_obj is not None:
                if st.button(
                    f"Auto-lookup Coordinates for '{st_obj['station_name']}' (OpenStreetMap)",
                    key=f"geo_st_{st_obj['station_name']}",
                ):
                    query = st_obj.get("location") or st_obj["station_name"]
                    geo = geocode_location(query)
                    if geo["success"]:
                        upsert_supply_station(
                            station_name=st_obj["station_name"],
                            location=st_obj.get("location") or "",
                            latitude=geo["latitude"],
                            longitude=geo["longitude"],
                            db_path=DEFAULT_DB_PATH,
                        )
                        if geo.get("warning"):
                            st.warning(geo["warning"])
                        else:
                            st.success(f"Found: {geo['display_name']} ({geo['latitude']}, {geo['longitude']})")
                        st.rerun()
                    else:
                        st.error(geo["error"])
            with st.form(f"st_coord_form_{sel_st}"):
                s_name = st.text_input("Station name", value="" if st_obj is None else st_obj["station_name"], disabled=st_obj is not None)
                s_loc = st.text_input(
                    "Location (city / district / state)",
                    value="" if st_obj is None else (st_obj.get("location") or ""),
                    placeholder="e.g. Versamedi, Kutch, Gujarat",
                )
                s_lat = st.text_input(
                    "Latitude",
                    value="" if (st_obj is None or st_obj["latitude"] is None) else str(st_obj["latitude"]),
                )
                s_lon = st.text_input(
                    "Longitude",
                    value="" if (st_obj is None or st_obj["longitude"] is None) else str(st_obj["longitude"]),
                )
                if st.form_submit_button("Save Station Details"):
                    try:
                        lat_v = float(s_lat.strip()) if s_lat.strip() else None
                        lon_v = float(s_lon.strip()) if s_lon.strip() else None
                    except ValueError:
                        st.error("Latitude and longitude must be valid numbers.")
                    else:
                        res = upsert_supply_station(
                            station_name=s_name,
                            location=s_loc,
                            latitude=lat_v,
                            longitude=lon_v,
                            db_path=DEFAULT_DB_PATH,
                        )
                        if res["success"]:
                            st.success(res["message"])
                            st.rerun()
                        else:
                            st.error(res["message"])

    with tab_aws:
        st.subheader("Amazon Bedrock — AI Model")
        llm_info = get_llm_status()
        if llm_info["configured"] and llm_info["provider"] == "bedrock":
            st.success(f"Active AI provider: {llm_info['message']}")
            if st.button("Test Bedrock Connection"):
                import time
                from schemas import IntentClassification

                try:
                    t0 = time.perf_counter()
                    ext = _get_extractor()
                    res = ext.extract(
                        IntentClassification,
                        "Classify intent for: 'Show inventory'. Return only the intent.",
                    )
                    ms = (time.perf_counter() - t0) * 1000
                    st.success(f"Bedrock responded in {ms:.0f} ms! Predicted intent: `{res.intent}`")
                except Exception as exc:
                    st.error(f"Bedrock test failed: {exc}")
        elif llm_info["provider"] == "bedrock":
            st.warning(llm_info["message"])
        else:
            st.info(
                f"Currently using `{llm_info['message']}`. Set `LLM_PROVIDER=bedrock` in `.env` to switch to Amazon Bedrock."
            )

        st.divider()
        st.subheader("Amazon SNS — Automated Request Alerts")
        sns_status = get_sns_status()
        if sns_status["configured"]:
            st.success(sns_status["message"])
        else:
            st.warning(sns_status["message"])
        st.caption(
            "Alerts are sent automatically only when a Supply Station Officer submits a "
            "**high** or **critical** priority request. Warehouse Officers and Admins cannot send alerts."
        )

        st.divider()
        st.subheader("Amazon S3 — Dispatch Manifests & Database Backups")
        s3_status = get_s3_status()
        if s3_status["configured"]:
            st.success(s3_status["message"])
        else:
            st.warning(s3_status["message"])

        c_bk, c_mn = st.columns(2)
        with c_bk:
            st.markdown("#### Database Backup")
            st.caption("Uploads a consistent SQLite snapshot to `backups/` in your S3 bucket.")
            if st.button("Upload Database Backup to S3", type="primary", disabled=not s3_status["configured"]):
                res = upload_database_backup(db_path=DEFAULT_DB_PATH)
                if res["success"]:
                    st.success(res["message"])
                else:
                    st.error(res["message"])

        with c_mn:
            st.markdown("#### Upload Dispatch Manifest")
            dispatched_allocs = [
                a for a in allocs if a["status"] in ("dispatched", "delivered")
            ]
            if dispatched_allocs:
                sel_alloc = st.selectbox(
                    "Allocation",
                    options=[a["allocation_code"] for a in dispatched_allocs],
                    format_func=lambda code: next(
                        f"{a['allocation_code']} [{a['status']}] — {a['location_name']}"
                        for a in dispatched_allocs
                        if a["allocation_code"] == code
                    ),
                    key="s3_manifest_pick",
                )
                if st.button("Upload Manifest JSON to S3", disabled=not s3_status["configured"]):
                    res = upload_dispatch_manifest(sel_alloc, db_path=DEFAULT_DB_PATH)
                    if res.get("uploaded"):
                        st.success(f"Uploaded to `{res['s3_uri']}`")
                    else:
                        st.error(res.get("error") or res.get("reason") or "Upload failed.")
            else:
                st.caption("Dispatched allocations will automatically upload JSON manifests to S3.")

        st.divider()
        st.markdown("#### Objects Stored in S3")
        if s3_status["configured"]:
            folder_filter = st.selectbox("Folder", options=["All", "manifests", "backups"], key="s3_folder_filter")
            obj_res = list_s3_objects(
                folder="" if folder_filter == "All" else folder_filter,
                max_keys=50,
            )
            if obj_res["success"]:
                objects = obj_res["objects"]
                if objects:
                    st.dataframe(
                        [
                            {
                                "Key": o["key"],
                                "Size (bytes)": o["size_bytes"],
                                "Last Modified": o["last_modified"],
                            }
                            for o in objects
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                    pick_key = st.selectbox(
                        "Generate private download link for object",
                        options=[o["key"] for o in objects],
                        key="s3_dl_pick",
                    )
                    if st.button("Generate 1-Hour Download Link"):
                        url_res = get_presigned_download_url(pick_key)
                        if url_res["success"]:
                            st.link_button("Download from S3", url_res["url"])
                        else:
                            st.error(url_res["message"])
                else:
                    st.info("No files uploaded under this prefix yet.")
            else:
                st.error(obj_res["message"])
        else:
            st.info("Configure `S3_BUCKET_NAME` and AWS credentials in `.env` to browse S3 objects.")

    with tab_tx:
        st.subheader("Inventory Transaction History")
        txs = get_transaction_history(db_path=DEFAULT_DB_PATH).get("transactions", [])
        if txs:
            st.dataframe(
                [
                    {
                        "Code": t["transaction_code"],
                        "Timestamp": t["timestamp"],
                        "Warehouse": t["warehouse_code"],
                        "Resource": t["resource_code"],
                        "Type": t["transaction_type"],
                        "Change": t["quantity_change"],
                        "Allocation": t["allocation_code"] or "",
                        "Notes": t["notes"],
                    }
                    for t in txs
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No transactions recorded yet.")


# ============================================================
# SUPPLY STATION OFFICER PORTAL
# ============================================================


def _render_supply_station_dashboard(user: dict[str, Any]) -> None:
    station = user["station_name"]
    st.title(f"Supply Station Portal — {station}")
    st.caption(
        f"Submit supply requests for **{station}** and confirm final delivery when shipments arrive. "
        "Warehouse operations, restocking, and allocations are handled by Warehouse Officers."
    )

    all_allocs = list_allocations(db_path=DEFAULT_DB_PATH).get("allocations", [])
    my_allocs = [a for a in all_allocs if _same_station(a["location_name"], station)]
    awaiting_delivery = [a for a in my_allocs if a["status"] == "dispatched"]

    all_pending = get_pending_requests(DEFAULT_DB_PATH).get("requests", [])
    my_open_reqs = [r for r in all_pending if _same_station(r["location_name"], station)]

    resources = list_resources(DEFAULT_DB_PATH).get("resources", [])

    m1, m2, m3 = st.columns(3)
    m1.metric("Awaiting Delivery Confirmation", len(awaiting_delivery))
    m2.metric("My Open Requests", len(my_open_reqs))
    m3.metric("Total Station Shipments", len(my_allocs))

    if awaiting_delivery:
        st.warning(
            f"🚚 **{len(awaiting_delivery)} dispatched shipment(s)** are awaiting your final delivery confirmation!"
        )

    tab_alerts, tab_station, tab_ai = st.tabs(
        ["Incoming Deliveries", "My Station Requests", "AI Assistant"]
    )

    with tab_alerts:
        st.subheader("Dispatched Shipments Awaiting Confirmation")
        if not awaiting_delivery:
            st.info("No dispatched shipments waiting for confirmation right now.")
        else:
            for a in awaiting_delivery:
                items_str = ", ".join(
                    f"{i['resource_code']} ({i['resource_name']}): {i['quantity_allocated']} {i['unit']}"
                    for i in a["items"]
                )
                with st.expander(
                    f"📦 {a['allocation_code']} — Request {a['request_code']} | {items_str}",
                    expanded=True,
                ):
                    st.write(f"**From Warehouse:** {a['warehouse_code']} ({a['warehouse_name']})")
                    st.write(f"**Items:** {items_str}")
                    ack = st.checkbox(
                        f"I confirm that all listed supplies for {a['allocation_code']} were physically received at {station}.",
                        key=f"ack_{a['allocation_code']}",
                    )
                    if st.button(
                        "Confirm Delivery Received",
                        key=f"deliv_{a['allocation_code']}",
                        type="primary",
                        disabled=not ack,
                    ):
                        if not has_permission(user["role"], "confirm_delivery"):
                            st.error("Permission denied.")
                        elif not _same_station(a["location_name"], station):
                            st.error("Permission denied: Shipment does not belong to your station.")
                        else:
                            res = confirm_delivery(a["allocation_code"], db_path=DEFAULT_DB_PATH)
                            if res["success"]:
                                st.success(res["message"])
                                st.rerun()
                            else:
                                st.error(res["message"])

    with tab_station:
        st.subheader(f"Submit New Supply Request for {station}")
        if not resources:
            st.info("No resource types are registered yet. Contact a Warehouse Officer.")
        else:
            with st.form("station_req_form", clear_on_submit=True):
                st.text_input("Station (locked to your account)", value=station, disabled=True)
                c1, c2 = st.columns(2)
                people = c1.number_input("People affected", min_value=1, value=50, step=10)
                priority = c2.selectbox("Priority", options=["critical", "high", "medium", "low"], index=2)
                st.markdown("**Requested quantities (leave 0 for items not needed):**")
                req_items: list[dict[str, Any]] = []
                item_cols = st.columns(min(3, len(resources)))
                for idx, r in enumerate(resources):
                    qty = item_cols[idx % len(item_cols)].number_input(
                        f"{r['resource_name']} ({r['unit']})",
                        min_value=0,
                        value=0,
                        step=10,
                        key=f"req_qty_{r['resource_code']}",
                    )
                    if qty > 0:
                        req_items.append({"resource_code": r["resource_code"], "quantity_required": int(qty)})
                if st.form_submit_button("Send Supply Request to Warehouse Officer", type="primary"):
                    if not has_permission(user["role"], "create_request"):
                        st.error("Permission denied.")
                    elif not req_items:
                        st.error("Enter a positive quantity for at least one resource.")
                    else:
                        res = create_request(
                            location_name=station,
                            people_affected=int(people),
                            priority=priority,
                            items=req_items,
                            db_path=DEFAULT_DB_PATH,
                            actor_role=user["role"],
                        )
                        if res["success"]:
                            st.success(res["message"])
                            st.rerun()
                        else:
                            st.error(res["message"])

        st.divider()
        st.subheader("My Open Requests")
        if not my_open_reqs:
            st.info("No open requests for your station.")
        else:
            for req in my_open_reqs:
                with st.expander(
                    f"[{req['priority'].upper()}] {req['request_code']} — "
                    f"{req['people_affected']} people | status: {req['status']}"
                ):
                    details = get_request_details(req["request_code"], DEFAULT_DB_PATH)
                    if details["success"]:
                        st.dataframe(
                            [
                                {
                                    "Item Code": i["item_code"],
                                    "Resource": f"{i['resource_code']} ({i['resource_name']})",
                                    "Required": f"{i['quantity_required']} {i['unit']}",
                                    "Delivered": f"{i['quantity_delivered']} {i['unit']}",
                                    "Remaining": f"{i['remaining']} {i['unit']}",
                                }
                                for i in details["items"]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )

        st.divider()
        st.subheader("My Station Allocation History")
        if my_allocs:
            st.dataframe(
                [
                    {
                        "Allocation": a["allocation_code"],
                        "Request": a["request_code"],
                        "Status": a["status"],
                        "Items": ", ".join(
                            f"{i['resource_code']}: {i['quantity_allocated']} {i['unit']}" for i in a["items"]
                        ),
                    }
                    for a in my_allocs
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No allocations for your station yet.")

    with tab_map:
        st.subheader("Live Relief Operations Map")
        st.caption(
            "Warehouses are marked with a house icon, supply stations with priority-colored circles, "
            "and approved/dispatched allocations are drawn along real road routes (cached via OSRM)."
        )
        c_t1, c_t2 = st.columns(2)
        show_dispatched = c_t1.checkbox("Include dispatched routes (dashed green)", value=True)
        fetch_roads = c_t2.checkbox("Fetch missing road routes via OSRM", value=True)

        map_data = build_map_data(
            db_path=DEFAULT_DB_PATH,
            include_dispatched=show_dispatched,
            fetch_missing_routes=fetch_roads,
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Mapped Warehouses", len(map_data["warehouses"]))
        mc2.metric("Mapped Supply Stations", len(map_data["stations"]))
        mc3.metric("Active Routes Drawn", len(map_data["routes"]))

        if map_data["warehouses"] or map_data["stations"]:
            components.html(render_map_html(map_data, height=560), height=575, scrolling=False)
        else:
            st.info("No warehouses or supply stations have coordinates yet. Add them in **Distances & Routing**.")

        if map_data["missing_coords"]:
            with st.expander(f"Locations missing coordinates ({len(map_data['missing_coords'])})"):
                for item in map_data["missing_coords"]:
                    st.write(f"- {item}")

        if map_data["route_warnings"]:
            with st.expander(f"Route notes ({len(map_data['route_warnings'])})"):
                for warn in map_data["route_warnings"]:
                    st.warning(warn)

    with tab_ai:
        st.subheader("Supply Station AI Assistant")
        _render_chat_panel(
            user=user,
            quick_prompts=[
                "Show my pending requests",
                "Show allocations",
                "Show resource types",
            ],
            placeholder=f"e.g. We need 200 litres of water for 80 people, high priority",
        )


def main() -> None:
    created_default_admin = _bootstrap_db()
    user = st.session_state.get("user")
    if not user:
        _render_login(created_default_admin)
        return

    _render_sidebar(user)
    role = user["role"]
    if role == ROLE_ADMIN:
        _render_admin_dashboard(user)
    elif role == ROLE_WAREHOUSE_OFFICER:
        _render_warehouse_dashboard(user)
    elif role == ROLE_SUPPLY_STATION_OFFICER:
        _render_supply_station_dashboard(user)
    else:
        st.error("Unknown role. Please sign out and contact an administrator.")


if __name__ == "__main__":
    main()
