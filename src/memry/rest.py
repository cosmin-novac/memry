"""Self-hosting server: REST API + minimal dashboard + MCP over HTTP.

    memry serve --host 0.0.0.0 --port 8787

Endpoints:
    GET  /                       dashboard
    GET  /health
    GET  /api/v1/memories        ?user_id=&limit=&include_invalid=&<filters>
    POST /api/v1/memories        {content|messages, user_id?, infer?, ...}
    GET  /api/v1/memories/{id}
    PATCH  /api/v1/memories/{id} {content?, importance?, categories?}
    DELETE /api/v1/memories/{id} ?hard=true
    GET  /api/v1/memories/{id}/history
    POST /api/v1/search          {query, user_id?, limit?, <filters>}
    POST /api/v1/context         {query, user_id?, token_budget?, <filters>}
    GET  /api/v1/stats
    /mcp                         MCP streamable-HTTP endpoint

Filters (memry.filters), hard pre-filters applied before ranking: when,
about, happened, said, entity, entity_type, tag, contains, memory_type, and
a phrase in double quotes inside the query. A search sending any of the
named ones answers {results, filters, note?, nearest?} instead of a list.

Auth: set MEMRY_API_KEY to require ``Authorization: Bearer <key>`` on /api
and /mcp. Without it the server is open - bind to localhost or a private net.
Clients that cannot send headers (claude.ai custom connectors) may embed the
key in the MCP URL instead: ``/mcp/<key>`` or ``/mcp?key=<key>``.

Tenant keys (MEMRY_TENANTS) work on both transports and are confined to their
own ``<tenant>::<user>`` namespace; the admin key is unconfined. See
memry.principal for how that identity is derived and enforced.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any
from urllib.parse import parse_qs

from mcp.server.auth.provider import construct_redirect_uri
from mcp.server.auth.routes import create_auth_routes, create_protected_resource_routes
from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
from pydantic import AnyHttpUrl
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Mount, Route

from .about import ResponseTimeMiddleware, ResponseWindow, about_payload
from .accounts import SESSION_TTL, AccountStore, default_auth_db_path
from .config import Config, require_models
from .enrichment import EnrichmentWorker
from .filters import Filters
from .intelligence.when import describe_when_asked, next_occurrence, parse_when
from .models import NAMED_ENTITY_TYPES, TOPIC_TYPE
from .mcp_server import PRINCIPAL_SCOPE_KEY, create_server
from .oauth import MEMRY_SCOPE, MemryOAuthProvider
from .principal import ADMIN, Principal
from .snapshot import SnapshotScheduler
from .store import MemoryStore

SESSION_COOKIE = "memry_session"

_DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Memry dashboard</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cpath d='M12,50 L12,30 Q12,20 21,20 Q30,20 30,30 L30,50 M30,30 Q30,20 39,20 Q48,20 48,30 L48,50' fill='none' stroke='%2314b8a6' stroke-width='7' stroke-linecap='round'/%3E%3Ccircle cx='47' cy='10.5' r='4.5' fill='%2314b8a6'/%3E%3Ccircle cx='56' cy='20' r='3.2' fill='%2314b8a6' opacity='.85'/%3E%3Ccircle cx='57.5' cy='30' r='2.2' fill='%2314b8a6' opacity='.7'/%3E%3C/svg%3E">
<style>
:root{--bg:#0b0e14;--panel:#141a24;--line:#232c3b;--text:#dbe4f0;--dim:#8494ab;--accent:#5eead4;--warn:#f0a35e;--semantic:#5eead4;--procedural:#60a5fa;--episodic:#fbbf24;--working:#c084fc;font-size:15px}
@media (prefers-color-scheme: light){:root{--bg:#f5f7fa;--panel:#ffffff;--line:#dde4ee;--text:#1a2333;--dim:#5c6b82;--accent:#0d9488;--warn:#b45309;--semantic:#0d9488;--procedural:#2563eb;--episodic:#b45309;--working:#7c3aed}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:ui-sans-serif,system-ui,Segoe UI,sans-serif}
/* One scrollbar for the whole page, the pill below, on every box that scrolls
   as well as on the page itself. Firefox has no scrollbar pseudo-elements and
   gets the thin native bar instead, which Chromium would drop the pill for if
   these two properties were set for it as well. */
@supports not selector(::-webkit-scrollbar){*{scrollbar-width:thin;scrollbar-color:color-mix(in srgb,var(--dim) 45%,transparent) transparent}}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background-color:color-mix(in srgb,var(--dim) 40%,transparent);border-radius:99px;border:3px solid transparent;background-clip:padding-box}
::-webkit-scrollbar-thumb:hover{background-color:color-mix(in srgb,var(--accent) 65%,transparent)}
::-webkit-scrollbar-corner{background:transparent}
main{max-width:900px;margin:0 auto;padding:2rem 1rem}
h1{font-size:1.3rem;margin:.2rem 0 1rem}h1 span{color:var(--accent)}
h1 .datalinks{float:right;font-size:.75rem;font-weight:400;color:var(--dim)}
h1 .datalinks a{color:var(--dim);text-decoration:none;border-bottom:1px dotted var(--dim);cursor:help}
h1 .datalinks a:hover{color:var(--accent);border-bottom-color:var(--accent)}
h1 .datalinks .knowledge-link{display:inline-flex;align-items:center;justify-content:center;gap:.3rem;line-height:1.2;vertical-align:middle;background:var(--accent);color:#04211c;border:1px solid transparent;border-radius:999px;padding:.22rem .55rem;font-weight:700;cursor:pointer;box-shadow:0 0 0 1px color-mix(in srgb,var(--accent) 28%,transparent)}
h1 .datalinks .knowledge-link:hover{color:#04211c;border-color:transparent;filter:brightness(1.08)}
h1 .datalinks .knowledge-link .badge{min-width:1rem;padding:0 .3rem;border-radius:999px;background:#04211c;color:var(--accent);font-size:.68rem;line-height:1rem;text-align:center}
h1 .datalinks .knowledge-link .badge[hidden]{display:none}
.bar{display:flex;gap:.5rem;flex-wrap:wrap;margin-bottom:1rem}
input,button,textarea,select{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:.5rem .7rem}
.qwrap{position:relative;flex:1;min-width:12rem;display:flex}
.qwrap input{flex:1;padding-right:1.9rem}
#qclear{position:absolute;right:.3rem;top:50%;transform:translateY(-50%);border:none;background:none;color:var(--dim);padding:.2rem .4rem;font-size:.9rem;line-height:1;display:none}
#qclear:hover{color:var(--accent)}
.search-filters{display:grid;grid-template-columns:minmax(12rem,1fr) minmax(14rem,2fr);gap:.5rem;margin:-.45rem 0 1rem}
/* `display:grid` above beats the UA rule behind the `hidden` attribute, so the
   panel has to be hidden explicitly or it is never actually collapsed. */
.search-filters[hidden]{display:none}
.search-filters .range{display:flex;gap:.35rem;align-items:center}
.search-filters .range input{min-width:0}
.search-filters select[multiple]{height:9.5rem;padding:.15rem}
.search-filters optgroup{color:var(--dim);font-style:normal;font-weight:600}
.search-filters option{color:var(--text);font-weight:400}
.search-filters .picked{color:var(--accent)}
.search-filters label{display:flex;flex-direction:column;gap:.2rem;color:var(--dim);font-size:.72rem}
.search-filters input,.search-filters select{width:100%;min-width:0;color:var(--text)}
@media(max-width:650px){.search-filters{grid-template-columns:1fr}}
html.knowledge-open,body.knowledge-open{overflow:hidden}
.modal{position:fixed;inset:0;z-index:99998;background:rgba(0,0,0,.55);display:none;align-items:flex-start;justify-content:center;padding:4rem 1rem;overflow:auto;overscroll-behavior:contain}
.modal.on{display:flex}
.modal .sheet{background:var(--panel);border:1px solid var(--line);border-radius:12px;width:min(97vw,96rem);padding:1.2rem 1.3rem}
/* Entities: the selected one gets its own column beside the list, so choosing
   an entity does not push its detail below the list. Below the
   breakpoint it stacks and moves to the TOP, where a selection belongs. */
.entity-split{display:grid;grid-template-columns:1fr;gap:1.1rem;align-items:start}
@media(min-width:62rem){.entity-split{grid-template-columns:minmax(0,1.1fr) minmax(0,1fr)}}
.entity-side{min-width:0}
.entity-side:empty{display:none}
@media(max-width:62rem){.entity-side{order:-1}}
@media(min-width:62rem){.entity-side{position:sticky;top:.25rem;max-height:78vh;overflow:auto}}
.entity-side .detail{border:1px solid var(--line);border-radius:10px;padding:.75rem .85rem}
.modal h2{margin:.1rem 0 .2rem;font-size:1.05rem}.modal h2 .x{float:right;cursor:pointer;color:var(--dim);border:none;background:none;font-size:1rem}
.modal .hint{color:var(--dim);font-size:.8rem;margin:0 0 .9rem}
.passlog{margin-top:.25rem;font-variant-numeric:tabular-nums}
.tagrow .passlog.ran{border:0;padding:0;border-radius:0;font-size:.8rem;color:var(--semantic)}
.tagrow .passlog.err{border:0;padding:0;border-radius:0;font-size:.8rem;color:var(--warn)}
#upkeepwho{margin:0 0 .6rem}
.queue-tabs{margin:.2rem 0 .5rem}.queue-tabs .cnt{margin-left:.15rem}
.queue-body{border:1px solid var(--line);border-radius:8px;padding:.1rem .7rem}
.qrow{align-items:flex-start;gap:.6rem;padding:.55rem .1rem}.qrow .name{flex:1;min-width:0}.qrow .hint{margin:.15rem 0 0}
.qrow button,.foldapply button{flex:none;padding:.3rem .7rem;font-size:.8rem;white-space:nowrap}
.q-yes{border-color:var(--accent);color:var(--accent)}.q-no{color:var(--dim)}
.qdetail{margin-top:.25rem}.qdetail summary{cursor:pointer;color:var(--dim);font-size:.78rem}.qdetail ul{margin:.25rem 0 .3rem 1rem;padding:0;font-size:.8rem;color:var(--dim)}
.foldcard{display:flex;flex-direction:column;gap:.45rem;padding:.5rem 0}
.foldbar{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}.foldbar input[type=search]{flex:1;min-width:8rem;max-width:22rem}
.fold{display:grid;grid-template-columns:repeat(auto-fill,minmax(17rem,1fr));gap:0 1.2rem;max-height:22rem;overflow-y:auto;overflow-x:hidden;padding:.2rem .5rem;border:1px solid var(--line);border-radius:6px;background:var(--panel)}
.foldpick-row{display:flex;align-items:center;gap:.5rem;min-width:0;padding:.28rem 0;border-bottom:1px solid var(--line);font-size:.8rem;color:var(--text);cursor:pointer}.foldpick-row input{width:auto;margin:0;flex:none}.foldpick-row span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.upkeep-auto{margin-top:1.2rem}.upkeep-auto summary{cursor:pointer;font-weight:600;font-size:.95rem;margin-bottom:.5rem}
.tagrow{display:flex;align-items:center;gap:.5rem;padding:.32rem .1rem;border-bottom:1px solid var(--line)}
.tagrow input[type=checkbox]{width:auto;flex:none}
.tagrow .name{flex:1;min-width:0}
.tagrow .name b{font-weight:600}
.tagrow .cnt{color:var(--dim);font-size:.78rem}
.tagrow .badge{display:inline-block;min-width:1.15rem;padding:0 .35rem;margin-left:.35rem;border-radius:999px;background:var(--warn);color:var(--bg);font-size:.68rem;font-weight:700;line-height:1.15rem;text-align:center;vertical-align:middle}
.syn{border:1px solid var(--accent);color:var(--accent);border-radius:999px;padding:0 .45rem;font-size:.68rem}
.tagrow .act{border:none;background:none;color:var(--dim);cursor:pointer;padding:.15rem .35rem;font-size:.8rem}
.tagrow .act:hover{color:var(--accent)}.tagrow .act.del:hover{color:var(--warn)}
.tagbar{display:flex;gap:.5rem;flex-wrap:wrap;margin:.8rem 0;align-items:center}
.tagbar .sel{color:var(--dim);font-size:.82rem;margin-right:auto}
/* Entities: one list of people, things and tags, a chip per type. */
.type-chips{display:flex;gap:.35rem;flex-wrap:wrap;margin:.1rem 0 .55rem}
.type-chips button{padding:.18rem .6rem;font-size:.78rem;border-radius:999px}
.type-chips button[aria-pressed="true"]{border-color:var(--accent);color:var(--accent)}
.type-chips .cnt{margin-left:.3rem;color:var(--dim);font-size:.72rem}
.ent-count{color:var(--dim);font-size:.8rem;margin:0 0 .4rem}
.ent-group{display:flex;align-items:baseline;gap:.45rem;margin:.95rem 0 0;padding:0 .1rem .25rem;border-bottom:1px solid var(--line);color:var(--dim);font-size:.72rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase}
.ent-group .cnt{font-weight:400;letter-spacing:0}
.ent-combine{border:1px solid var(--accent);border-radius:8px;padding:.6rem .7rem;margin:.2rem 0 .8rem}
.ent-combine[hidden]{display:none}
.ent-combine .entity-duplicate{margin:.5rem 0 0}
input:focus,textarea:focus,select:focus{outline:2px solid var(--accent);outline-offset:-1px}
button{cursor:pointer}button.primary{background:var(--accent);color:#04211c;border-color:transparent;font-weight:600}
button.toggle[aria-pressed="true"]{border-color:var(--accent);color:var(--accent)}
/* A filter left on behind a collapsed panel would silently narrow every result,
   so the button carries a dot whenever one is active. */
button.toggle.active{border-color:var(--accent);color:var(--accent)}
#filterbtn svg{width:.85em;height:.85em;vertical-align:-.08em}
#filterdot{color:var(--accent);font-size:1.1em;line-height:0}
#addbtn{font-size:1.15rem;font-weight:650;line-height:1;padding:.42rem .72rem}
.knowledge-tabs{display:flex;gap:.4rem;flex-wrap:wrap;margin:.9rem 0}
.knowledge-tabs button[aria-pressed="true"]{border-color:var(--accent);color:var(--accent)}
.kpanel[hidden]{display:none}.entity-link,.entity-chip{border:1px solid var(--line);background:none;color:var(--accent);border-radius:999px;padding:.05rem .45rem;font-size:.78rem}
.entity-link{border:none;padding:.1rem .2rem}.entity-link:hover,.entity-chip:hover{border-color:var(--accent)}.entity-chip .chip-type{color:var(--dim)}
.when-chip{border-style:dashed;color:var(--dim)}
.detail{border:1px solid var(--line);border-radius:9px;padding:.75rem;margin:.7rem 0;background:color-mix(in srgb,var(--bg) 35%,transparent)}
.detail h3{margin:0 0 .35rem;font-size:1rem}.detail .description{line-height:1.45}.alias-list{display:flex;gap:.35rem;flex-wrap:wrap;margin:.4rem 0}.alias-list span{border:1px solid var(--line);border-radius:999px;padding:.05rem .45rem;font-size:.75rem;color:var(--dim)}
#stats{color:var(--dim);font-size:.85rem;margin-bottom:1rem}
.mem{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:.7rem .9rem;margin-bottom:.5rem}
.mem .meta{color:var(--dim);font-size:.78rem;margin-top:.35rem;display:flex;gap:.8rem;flex-wrap:wrap}
.mem .del,.mem .edit{float:right;border:none;background:none;color:var(--dim)}.mem .del:hover{color:var(--warn)}.mem .edit:hover{color:var(--accent)}
/* The memory list is a table on a wide screen: the text takes about half the
   row, then what it is about, its tags, when, and the numbers. A header click
   sorts the rows. On a narrow screen each row folds back into a card. */
#list.memtable{background:var(--panel);border:1px solid var(--line);border-radius:10px;margin-bottom:.5rem}
@media(min-width:75rem){#list.memtable{margin-inline:calc(50% - min(36rem,50vw - 1.5rem))}}
.mrow,.mhead{display:grid;grid-template-columns:var(--memcols);gap:.3rem .7rem;align-items:start;padding:.55rem .8rem;border-bottom:1px solid var(--line)}
.mrow:last-child{border-bottom:none}.mrow:hover{background:color-mix(in srgb,var(--accent) 4%,transparent)}
.mhead{padding-block:.35rem;color:var(--dim);font-size:.72rem;font-weight:700;letter-spacing:.05em;text-transform:uppercase;align-items:center}
.mhead>div{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}
.msort{border:none;background:none;padding:0;color:inherit;font:inherit;letter-spacing:inherit;text-transform:inherit;white-space:nowrap}
.msort:hover,.msort.on{color:var(--accent)}
.mrow .c-text{line-height:1.4;overflow-wrap:anywhere}.mrow .meta{color:var(--dim);font-size:.72rem;margin-top:.3rem;display:flex;gap:.6rem;flex-wrap:wrap;align-items:center}
.mrow .c-ent,.mrow .c-tags{display:flex;gap:.3rem;flex-wrap:wrap;min-width:0}
.mrow .entity-chip{max-width:100%;overflow-wrap:anywhere;text-align:left}
.mrow .c-ns,.mrow .c-date,.mrow .c-imp,.mrow .c-score{color:var(--dim);font-size:.78rem;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.mrow .c-date{display:flex;flex-direction:column;align-items:flex-start;gap:.2rem}.mrow .c-date .when-chip{font-size:.72rem}
.mrow .c-imp,.mrow .c-score,.mhead .c-imp,.mhead .c-score{justify-content:flex-end;text-align:right}
.mrow .c-act{display:flex;justify-content:flex-end}
.mrow .del,.mrow .edit{border:none;background:none;color:var(--dim);padding:.05rem .3rem}.mrow .del:hover{color:var(--warn)}.mrow .edit:hover{color:var(--accent)}
.memtable>.mem{margin:0;border:none;border-bottom:1px solid var(--line);border-radius:0}
.memtable>#morebar{margin:0;padding:.55rem .8rem}
@media(max-width:56rem){
  #list.memtable{background:none;border:none;border-radius:0}
  .mhead{grid-template-columns:none;display:flex;flex-wrap:wrap;gap:.3rem .9rem;border:none;padding:0 .2rem .45rem}
  .mhead>div:empty,.mhead .c-ent,.mhead .c-tags,.mhead .c-ns{display:none}
  .mrow{display:flex;flex-wrap:wrap;gap:.35rem .8rem;position:relative;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:.7rem .9rem;margin-bottom:.5rem}
  .mrow:last-child{border-bottom:1px solid var(--line)}
  .mrow .c-text{flex:1 0 100%;padding-right:3.4rem}.mrow .c-act{position:absolute;top:.55rem;right:.6rem}
  .mrow .c-ent:empty,.mrow .c-tags:empty,.mrow .c-score:empty{display:none}
  .mrow .c-date{flex-direction:row;flex-wrap:wrap}
  .mrow .c-imp::before{content:'imp '}.mrow .c-score::before{content:'score '}
  .memtable>.mem{border:1px solid var(--line);border-radius:10px;margin-bottom:.5rem}
  .memtable>#morebar{padding:0}
}
.tag{border:1px solid var(--line);border-radius:999px;padding:0 .5rem}
.memory-type{display:inline-flex;align-items:center;gap:.3rem;border-color:currentColor;font-weight:600}
.memory-type.semantic{color:var(--semantic)}.memory-type.procedural{color:var(--procedural)}
.memory-type.episodic{color:var(--episodic)}.memory-type.working{color:var(--working)}
.type-symbol{display:inline-block;width:.48rem;height:.48rem;background:currentColor;flex:none}
.memory-type.semantic .type-symbol{border-radius:50%}
.memory-type.episodic .type-symbol{width:0;height:0;background:none;border-left:.28rem solid transparent;border-right:.28rem solid transparent;border-bottom:.5rem solid currentColor}
.memory-type.working .type-symbol{background:none;border:1px solid currentColor;transform:rotate(45deg)}
.about-tabs{display:flex;gap:.4rem;flex-wrap:wrap;margin:.9rem 0}
.about-tabs button[aria-pressed="true"]{border-color:var(--accent);color:var(--accent)}
.apanel .step{padding:.7rem 0;border-bottom:1px solid var(--line)}
.apanel .step:last-child{border-bottom:none}
.apanel .step h3{margin:0 0 .25rem;font-size:.95rem;font-weight:600}
.apanel .step p{margin:0;line-height:1.5;color:var(--dim)}
.apanel .about-h{margin:1.1rem 0 .2rem;font-size:.95rem;font-weight:600}
.glossary{margin:.2rem 0;display:grid;grid-template-columns:1fr;gap:0}
@media(min-width:44rem){.glossary{grid-template-columns:11rem 1fr;column-gap:1rem}}
.glossary dt{font-weight:600;padding:.45rem 0 0}
.glossary dd{margin:0;padding:.45rem 0;color:var(--dim);line-height:1.5;border-bottom:1px solid var(--line)}
@media(max-width:44rem){.glossary dd{padding-top:.1rem}}
.meta button.distill{border:1px solid var(--warn);border-radius:999px;padding:0 .5rem;background:none;color:var(--warn);font-size:inherit}
.meta button.distill:hover{background:var(--warn);color:var(--bg)}
textarea{width:100%;min-height:70px;margin-bottom:.4rem}
.empty{color:var(--dim);padding:2rem;text-align:center}
#mapwrap{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:.4rem;margin-bottom:.7rem;overflow:hidden}
#map{display:block;width:100%;border-radius:8px}
#mapwrap:fullscreen,#mapwrap.maxed{padding:0;border:0;border-radius:0;background:var(--bg)}
#mapwrap:fullscreen #map,#mapwrap.maxed #map{border-radius:0}
#mapwrap.maxed{position:fixed;inset:0;z-index:99999}
.gx-ctrl{position:absolute;top:.6rem;right:.6rem;display:flex;gap:.4rem;align-items:flex-start;z-index:3;flex-wrap:wrap;justify-content:flex-end;max-width:calc(100% - 1.2rem)}
.gx-layouts,.gx-seg{display:flex}
.gx-ctrl .gx-layouts button,.gx-ctrl .gx-seg summary{border-radius:0;margin-left:-1px}
.gx-ctrl .gx-layouts button:first-child,.gx-ctrl .gx-seg .gx-types:first-child summary{border-radius:7px 0 0 7px;margin-left:0}
.gx-ctrl .gx-layouts button:last-child,.gx-ctrl .gx-seg .gx-types:last-child summary{border-radius:0 7px 7px 0}
.gx-ctrl .gx-layouts button:hover,.gx-ctrl .gx-seg summary:hover,.gx-ctrl .gx-seg .gx-types[open] summary{position:relative;z-index:1}
.gx-layouts button[aria-pressed="true"]{position:relative;color:var(--accent);border-color:var(--accent);background:color-mix(in srgb,var(--accent) 11%,var(--panel))}
.gx-ctrl button,.gx-types summary{background:color-mix(in srgb,var(--panel) 68%,transparent);border:1px solid var(--line);color:var(--dim);border-radius:7px;padding:.3rem .5rem;font-size:.72rem;cursor:pointer;backdrop-filter:blur(5px);line-height:1;list-style:none}
.gx-ctrl button:hover,.gx-types summary:hover{color:var(--accent);border-color:var(--accent)}
.gx-types[open] summary{color:var(--accent);border-color:var(--accent);background:color-mix(in srgb,var(--accent) 11%,var(--panel))}
.gx-types{position:relative}.gx-types summary::-webkit-details-marker{display:none}
.gx-type-menu{position:absolute;right:0;top:1.9rem;width:15rem;max-height:min(25rem,70vh);overflow:auto;background:color-mix(in srgb,var(--panel) 96%,transparent);border:1px solid var(--line);border-radius:9px;padding:.55rem;box-shadow:0 .7rem 2rem rgba(0,0,0,.28);backdrop-filter:blur(8px)}
.gx-type-option{display:flex;align-items:center;gap:.45rem;padding:.22rem .1rem;color:var(--text);font-size:.75rem;white-space:nowrap}.gx-type-option input{width:auto;margin:0}.gx-type-option .cnt{margin-left:auto}
.gx-type-head{display:flex;align-items:center;justify-content:space-between;gap:.5rem;margin:-.1rem 0 .45rem;padding-bottom:.45rem;border-bottom:1px solid var(--line);color:var(--dim);font-size:.72rem}
.gx-type-head .x{background:none;border:none;padding:0 .1rem;color:var(--dim);font-size:.85rem;line-height:1;cursor:pointer}
.gx-type-head .x:hover{color:var(--accent)}
.gx-type-actions{display:flex;gap:.35rem;margin-top:.45rem;padding-top:.45rem;border-top:1px solid var(--line)}
.gx-type-actions button{flex:1}
.gx-read{position:absolute;top:.6rem;left:.6rem;z-index:3;font-size:.75rem;color:var(--dim);background:color-mix(in srgb,var(--panel) 60%,transparent);border:1px solid var(--line);border-radius:7px;padding:.32rem .6rem;backdrop-filter:blur(5px);max-width:62%;pointer-events:none;opacity:0;transition:opacity .15s}
.gx-read.on{opacity:1}.gx-read b{color:var(--text)}
.gx-legend{position:absolute;right:.7rem;bottom:.5rem;z-index:3;display:flex;gap:.45rem .7rem;align-items:center;justify-content:flex-end;flex-wrap:wrap;max-width:calc(100% - 1.4rem);color:var(--dim);font-size:.66rem;pointer-events:none;opacity:.8}
.gx-legend span{display:inline-flex;gap:.28rem;align-items:center}.gx-shape{display:inline-block;width:.48rem;height:.48rem;background:var(--accent)}
.gx-shape.semantic{border-radius:50%;background:var(--semantic)}.gx-shape.procedural{border-radius:1px;background:var(--procedural)}.gx-shape.episodic{width:0;height:0;background:none;border-left:.28rem solid transparent;border-right:.28rem solid transparent;border-bottom:.5rem solid var(--episodic)}
.gx-shape.working{transform:rotate(45deg);background:transparent;border:1px solid var(--working)}
.gx-empty{position:absolute;inset:3rem 1rem 2rem;display:grid;place-items:center;color:var(--dim);font-size:.82rem;text-align:center;pointer-events:none}
.gx-empty[hidden]{display:none}
.map-entity-detail{margin:-.15rem 0 .8rem;padding:.75rem .85rem;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
.map-entity-detail[hidden]{display:none}.map-entity-detail h3{margin:0 0 .35rem;font-size:1rem}
/* The three things you can do to a name, side by side under it. */
.entity-actions{display:flex;flex-wrap:wrap;gap:.4rem;margin:.7rem 0 1rem;padding-top:.65rem;border-top:1px solid var(--line)}
.entity-actions .danger{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 55%,var(--line))}
.entity-actions button[aria-pressed="true"]{color:var(--accent);border-color:var(--accent)}
.entity-duplicate{display:flex;gap:.45rem;align-items:center;margin:-.6rem 0 1rem}
.entity-duplicate[hidden]{display:none}
.entity-duplicate select{flex:1;min-width:0}
@media(max-width:44rem){.entity-duplicate{flex-wrap:wrap}.entity-duplicate select{flex:1 0 100%}}
/* Header menu: the account name is the button, everything else sits under it. */
h1 .datalinks .menuwrap{position:relative;display:inline-block}
h1 .datalinks .menubtn{background:none;color:var(--dim);border:1px solid var(--line);border-radius:999px;padding:.22rem .55rem;font:inherit;font-size:.75rem;cursor:pointer}
h1 .datalinks .menubtn:hover,h1 .datalinks .menubtn[aria-expanded="true"]{color:var(--accent);border-color:var(--accent)}
h1 .datalinks .menu{position:absolute;right:0;top:1.75rem;z-index:99997;min-width:9.5rem;padding:.3rem;background:var(--panel);border:1px solid var(--line);border-radius:9px;box-shadow:0 .6rem 1.6rem rgba(0,0,0,.28);text-align:left}
h1 .datalinks .menu[hidden]{display:none}
h1 .datalinks .menu a,h1 .datalinks .menu button{display:block;width:100%;text-align:left;background:none;border:none;color:var(--text);font:inherit;font-size:.78rem;padding:.3rem .5rem;border-radius:6px;cursor:pointer;text-decoration:none}
h1 .datalinks .menu a:hover,h1 .datalinks .menu button:hover{background:color-mix(in srgb,var(--accent) 14%,transparent);color:var(--accent);border-color:transparent}
h1 .datalinks .menu .account-links[hidden]{display:none}
/* Timeline: one scrolling column, today in the middle of it. The sheet takes
   nearly the whole viewport and the column is the part of it that scrolls, so
   the heading and the close button stay put. */
#timemodal{padding:1.25rem 1rem}
#timemodal .sheet{display:flex;flex-direction:column;height:calc(100vh - 2.5rem);height:calc(100dvh - 2.5rem)}
.timeline{position:relative;flex:1;min-height:0;overflow-y:auto;padding:.1rem .5rem .1rem .2rem}
.timeline .tl-month{position:sticky;top:0;z-index:1;background:var(--panel);color:var(--dim);font-size:.72rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;padding:.5rem .2rem .3rem}
.timeline .tl-today{display:flex;align-items:center;gap:.5rem;color:var(--accent);font-size:.75rem;font-weight:700;padding:.4rem .2rem}
.timeline .tl-today::after{content:"";flex:1;height:1px;background:var(--accent)}
.timeline .tl-row{display:grid;grid-template-columns:8rem minmax(0,1fr) auto;gap:.6rem;align-items:start;width:100%;text-align:left;background:none;border:none;border-bottom:1px solid var(--line);border-radius:0;padding:.5rem .2rem;color:var(--text);font:inherit;cursor:pointer}
.timeline .tl-row:hover{background:color-mix(in srgb,var(--accent) 10%,transparent)}
.timeline .tl-when{color:var(--dim);font-size:.78rem;font-variant-numeric:tabular-nums;white-space:nowrap}
.timeline .tl-text{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;line-height:1.4;font-size:.85rem}
.timeline .tl-side{display:flex;gap:.35rem;align-items:center;flex-wrap:wrap;color:var(--dim);font-size:.78rem}
@media(max-width:44rem){.timeline .tl-row{grid-template-columns:1fr}}
</style></head><body><main>
<h1><svg viewBox="0 0 64 64" width="22" height="22" aria-hidden="true" style="color:var(--accent);vertical-align:-3px;margin-right:.35rem"><path d="M12,50 L12,30 Q12,20 21,20 Q30,20 30,30 L30,50 M30,30 Q30,20 39,20 Q48,20 48,30 L48,50" fill="none" stroke="currentColor" stroke-width="7" stroke-linecap="round"/><circle cx="47" cy="10.5" r="4.5" fill="currentColor"/><circle cx="56" cy="20" r="3.2" fill="currentColor" opacity=".85"/><circle cx="57.5" cy="30" r="2.2" fill="currentColor" opacity=".7"/></svg><span>Mem</span>ry <small style="color:var(--dim);font-weight:400">Dashboard</small>
<span class="datalinks"><a class="knowledge-link" href="#" onclick="openKnowledge();return false" title="What needs you, plus entities (the people, things and tags your memories are about) and the archive of what was removed.">Upkeep<span class="badge" id="upkeepbadge" hidden></span></a> <a class="knowledge-link" href="#" onclick="openTimeline();return false" title="Every memory that carries a time, in date order around today.">Timeline</a> <span class="menuwrap"><button class="menubtn" id="usermenubtn" aria-haspopup="menu" aria-expanded="false" onclick="toggleUserMenu();return false" title="Your account, and what you can do with this store.">@__WHOAMI__</button><div class="menu" id="usermenu" role="menu" hidden><button role="menuitem" onclick="menuExport()" title="Download a lossless Memry backup containing memories, entity links, provenance, relations, timestamps, IDs, and history for this account.">export</button><button role="menuitem" id="importbtn" onclick="chooseImportFile()" title="Restore a lossless Memry backup exactly. Legacy memory-only JSON and JSONL files remain supported as additive imports.">import</button><button role="menuitem" onclick="menuAbout()" title="What Memry does with what you tell it, in plain words.">about</button><span class="account-links" id="accountlinks" data-account="__WHOAMI__"><a role="menuitem" href="/logout" title="Sign out of this Memry dashboard.">sign out</a></span></div></span></span></h1>
<div id="stats">loading…</div>
<div class="bar">
  <span class="qwrap"><input id="q" placeholder="search memories…" oninput="toggleClear()">
    <button id="qclear" type="button" title="clear search and show all" onclick="clearSearch()">✕</button></span>
  <button class="primary" onclick="search()" title="Search memories using the text and filters above.">Search</button>
  <button class="toggle" id="filterbtn" onclick="togglePanel('filters')" title="Filter by date, or by what the memories are about: a person, a thing or a tag." aria-label="Filters"><svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M1 2.5A.5.5 0 0 1 1.5 2h13a.5.5 0 0 1 .38.82L10 8.7V13a.5.5 0 0 1-.72.45l-3-1.5A.5.5 0 0 1 6 11.5V8.7L1.12 2.82A.5.5 0 0 1 1 2.5Z"/></svg><span id="filterdot" hidden>•</span></button>
  <button class="toggle" id="addbtn" onclick="togglePanel('add')" title="Add a memory." aria-label="Add a memory">+</button>
  <button class="toggle" id="mapbtn" onclick="togglePanel('map')" title="Show or hide the memory map.">Map</button>
</div>
<div class="search-filters" id="filterpanel" aria-label="Search filters" hidden>
  <label>Date range<span class="range">
    <input id="filter-date" type="date" title="from" onchange="toggleClear()">
    <span class="cnt">to</span>
    <input id="filter-date-to" type="date" title="to" onchange="toggleClear()">
  </span></label>
  <label><span>About <span class="picked" id="aboutcount"></span></span>
    <input id="filter-about-q" type="search" placeholder="find a name..." oninput="filterAboutOptions()"
           title="Show only the names that contain this. What you picked stays in the list.">
    <select id="filter-about" multiple size="8" title="Show only the memories about what you pick. Ctrl or cmd click picks several. Two tags match either tag, two people or things match either one, and a tag with a person or thing matches the memories that have both." onchange="toggleClear()"></select></label>
</div>
<input type="file" id="importfile" accept=".json,.jsonl,.txt,application/json" hidden onchange="importMemories(this.files[0]);this.value=''">
<div id="addpanel" hidden>
<textarea id="newmem" placeholder="Add to memory… (extraction runs if an LLM is configured)"></textarea>
<div class="bar">
  <input id="newcats" placeholder="tags, comma separated (optional)" style="flex:1;min-width:10rem">
  <button class="primary" onclick="add(true)">Add (infer)</button>
  <button onclick="add(false)">Add verbatim</button>
</div>
</div>
<div id="mapwrap" hidden><canvas id="map"></canvas>
<div class="gx-ctrl">
  <span class="gx-layouts" id="mapLayouts" role="group" aria-label="Map layout">
    <button type="button" data-layout="islands" title="Entities that share memories sit together. Every marker is one memory.">Islands</button>
    <button type="button" data-layout="heat" title="Distance from the middle is the time since the newest memory about an entity.">Heat core</button>
    <button type="button" data-layout="lanes" title="One lane per group, the newest memories on the right.">Lanes</button>
    <button type="button" data-layout="galaxy" title="Rings by how many memories mention an entity.">Galaxy</button>
  </span>
  <span class="gx-seg">
  <details class="gx-types" id="mapEntityFilter">
    <summary id="mapEntitiesBtn" title="Choose which types of entity the map shows. Tags are one of the types, off until you turn them on.">Entities</summary>
    <div class="gx-type-menu">
      <div class="gx-type-head"><span>Entity types</span>
        <button type="button" class="x" onclick="closeMapEntityFilter()" title="close">x</button></div>
      <div id="mapEntityTypeOptions"></div>
      <div class="gx-type-actions">
        <button type="button" onclick="setMapEntityTypes('defaults')" title="Show every type except concept, other and tag.">defaults</button>
        <button type="button" onclick="setMapEntityTypes('all')" title="Show every type, tags included.">all</button>
        <button type="button" onclick="setMapEntityTypes('none')" title="Hide every type.">none</button>
      </div>
    </div>
  </details>
  <details class="gx-types" id="mapGroupMenu">
    <summary id="mapGroupsBtn" title="Choose how the map groups entities, and whether you are drawn as an entity.">Groups</summary>
    <div class="gx-type-menu">
      <div class="gx-type-head"><span>Groups</span>
        <button type="button" class="x" onclick="document.getElementById('mapGroupMenu').open=false" title="close">x</button></div>
      <label class="gx-type-option" title="On: each entity is one bubble holding all its memories. Off: every memory is a dot of its own, on the day it was said; in Lanes each entity is a row of its own, in the other layouts a faint ring among its memories. Kept per layout; Lanes start with it off."><input type="checkbox" id="mapBundleByEntity" onchange="setMapBundling(this.checked)"><span>Show memories grouped by entity</span></label>
      <label class="gx-type-option" title="Entities that share memories sit together: as an island, a sector of the heat core, a lane. Kept per layout."><input type="checkbox" id="mapGroupByLinks" onchange="setMapGrouping(this.checked)"><span>Show memories clustered</span></label>
      <label class="gx-type-option" title="You are in most memories. Off: you are left off the map, and those memories show only under the other things they are about."><input type="checkbox" id="mapShowOwner" onchange="setMapShowOwner(this.checked)"><span>Group the user's memories</span></label>
    </div>
  </details>
  </span>
  <button id="fsBtn" title="Open the map fullscreen." aria-label="Fullscreen">⤢</button>
</div>
<div class="gx-read" id="mapread"></div>
<div class="gx-legend" aria-label="Memory type shapes">
  <span data-memory-type="semantic"><i class="gx-shape semantic"></i>semantic</span><span data-memory-type="procedural"><i class="gx-shape procedural"></i>procedural</span>
  <span data-memory-type="episodic"><i class="gx-shape episodic"></i>episodic</span><span data-memory-type="working"><i class="gx-shape working"></i>working</span>
</div>
<div class="gx-empty" id="mapempty" hidden></div></div>
<section class="map-entity-detail" id="mapentitydetail" aria-live="polite" hidden></section>
<div id="list"></div>
<div class="modal" id="aboutmodal"><div class="sheet" style="width:min(96vw,54rem)">
<h2><button class="x" onclick="closeAbout()" title="close">x</button>About Memry</h2>
<div class="about-tabs">
  <button id="atab-how" onclick="showAbout('how')">How it works</button>
  <button id="atab-words" onclick="showAbout('words')">Glossary</button>
  <button id="atab-server" onclick="showAbout('server')">This server</button>
</div>
<section class="apanel" id="apanel-how">
  <div class="step"><h3>Nothing you say is thrown away</h3>
  <p>Every message you save is kept exactly as you wrote it, and that copy is never edited. Everything else here is worked out from it, so if a later step gets something wrong, the original is still there to redo it from.</p></div>

  <div class="step"><h3>Long messages get split into single facts</h3>
  <p>Tell it three things in one paragraph and you get three memories, not one blob. Each one can then be found, corrected or deleted on its own, without disturbing the other two.</p></div>

  <div class="step"><h3>New facts are checked against what is already known</h3>
  <p>Say the same thing twice and the second one is dropped. Add a detail and the existing memory is filled in. Contradict yourself and the old version is retired in favour of the new one - kept, but marked as no longer true, so you can see what changed and when.</p></div>

  <div class="step"><h3>Every memory gets tags</h3>
  <p>Tags are subjects, and they are deliberately narrow: <i>liver health</i> rather than <i>health</i>. A tag as broad as "health" would put your gym routine and your blood tests in the same bucket, which helps nobody. Click any tag on a memory to pull up everything filed under it.</p></div>

  <div class="step"><h3>People and things get their own pages</h3>
  <p>When a name keeps coming up - someone you work with, a company, a project - it gets an entry that gathers everything known about it in one place, with the memories that back each part. Two people with the same name stay separate until there is real reason to think they are one person.</p></div>

  <div class="step"><h3>It also remembers how things connect</h3>
  <p>"Ada works on Helios" and "Helios runs on Postgres" are stored as links rather than sentences. That is why asking what database Ada's project uses can find the answer, even though the memory that holds it never mentions Ada.</p></div>

  <div class="step"><h3>Search does three things at once</h3>
  <p>It matches on meaning, so "blood test" finds a memory about liver results. It matches on exact words, so codes, names and numbers still work. And it follows those links between things. The three sets of results are combined, with newer and more important memories nudged up.</p></div>

  <div class="step"><h3>Old events sink; standing instructions do not</h3>
  <p>A note about a meeting last spring gradually stops crowding your results. "Always answer briefly" keeps its weight, because a rule does not expire the way an appointment does. Nothing disappears on its own - it just stops coming first.</p></div>

  <div class="step"><h3>It tidies up on a schedule</h3>
  <p>Duplicate people get merged once it is clear they are the same. Names that were never really things - a bare year, an amount, a greeting - get removed. Tags that have drifted into two spellings get flagged. Anything less than obvious waits for you to confirm it, under Upkeep, where you can also pause all of it.</p></div>

  <div class="step"><h3>Deleting takes two steps, on purpose</h3>
  <p>Deleting a memory takes it out of search but keeps the record, in Upkeep &gt; Archive. From there you can put it back, or delete it for good. Only that second step is permanent.</p></div>

  <div class="step"><h3>You can take everything with you</h3>
  <p>Export downloads the whole store - memories, people, links, history, timestamps - in a form that restores exactly. Every change ever made to a memory is recorded, so you can always see what happened to it.</p></div>
</section>
<section class="apanel" id="apanel-words" hidden>
  <p class="hint">The words that show up around the app, in plain terms.</p>
  <dl class="glossary">
    <dt>Memory</dt><dd>One fact, kept on its own. The thing everything else here is about.</dd>
    <dt>Episode</dt><dd>The raw message you originally sent, stored word for word and never edited. Memories are worked out from episodes; if extraction ever needs redoing, this is what it is redone from. One message can produce several memories, which is why the two numbers differ.</dd>
    <dt>Tag</dt><dd>A subject a memory is filed under, like <i>2026 taxes</i>. A memory can have a few. Clicking one filters to everything under it.</dd>
    <dt>Entity</dt><dd>A person, a thing or a tag your memories are about, with its own page collecting what is known about it. Upkeep &gt; Entities lists them all.</dd>
    <dt>Entity type</dt><dd>What an entity is: a person, a tag, or a kind of thing (organization, project, product, place, event, document, code, concept or other). Every tag is an entity of its own, which the memories filed under it mention. The type keeps unrelated things with the same name apart and filters the Entities list and the map. It does not change search ranking.</dd>
    <dt>Relation</dt><dd>A link between two entities, like "Ada works on Helios". Search follows these to reach answers that share no words with your question.</dd>
    <dt>Invalidated</dt><dd>A memory that is no longer treated as true, but is still on file. Happens when you delete it, or when something you said later contradicted it. It stops appearing in search; it does not stop existing.</dd>
    <dt>Superseded</dt><dd>An invalidated memory that was replaced by a specific newer one - the old version of a fact you updated. It stays attached to its replacement as history. When the replacement came from a contradiction or an update (a value that changed, or a detail merged in), it is listed under Archive, where you can undo it. An old version an update replaced is still found by search, after the current one, with the date it held until. Memry never replaces an important memory without asking you first.</dd>
    <dt>Forgotten</dt><dd>An invalidated memory that nothing replaced - you deleted it, or an older version of Memry let it fade out. Nothing is forgotten for its age now. These are listed on their own tab, where you can restore one or delete it permanently.</dd>
    <dt>Importance</dt><dd>How much weight a memory carries in results, from 0 to 1. Set when it is saved.</dd>
    <dt>Recency</dt><dd>Newer memories get a small lift in results, so an older one weighs a little less. Age never removes a memory.</dd>
    <dt>Consolidation</dt><dd>Merging several memories that say the same thing into one that keeps every detail. The originals become forgotten, not deleted.</dd>
    <dt>Merge proposal</dt><dd>Two entities that might be the same, waiting for you to say yes or no.</dd>
    <dt>Embedding</dt><dd>A memory turned into numbers so that similar meanings sit near each other. This is what makes "blood test" find "liver results".</dd>
    <dt>Distillation</dt><dd>Turning a raw saved message into separate facts. Usually happens moments after saving; a memory says "not distilled" if it is still waiting.</dd>
    <dt>Namespace</dt><dd>Whose memories these are. Yours are separate from every other account's.</dd>
  </dl>
</section>
<section class="apanel" id="apanel-server" hidden>
  <p class="hint">What this particular Memry is running.</p>
  <div id="serverinfo"></div>
  <div id="aboutinfo"></div>
</section>
</div></div>
<div class="modal" id="knowmodal"><div class="sheet">
<h2><button class="x" onclick="closeKnowledge()" title="close">x</button>Upkeep</h2>
<p class="hint">What needs a yes or a no from you, the people, things and tags your memories are about, and the archive of what was removed.</p>
<div class="knowledge-tabs">
  <button id="ktab-maintenance" onclick="showKnowledge('maintenance')">Upkeep</button>
  <button id="ktab-entities" onclick="showKnowledge('entities')">Entities</button>
  <button id="ktab-forgotten" onclick="showKnowledge('forgotten')">Archive</button>
</div>
<section class="kpanel" id="kpanel-entities" hidden>
  <div class="entity-split">
    <div class="entity-main">
      <div class="tagbar">
        <span class="sel" id="entsel">none selected</span>
        <button id="entcombinebtn" onclick="combineSelected()" title="Make the checked entries one: pick the one to keep and the rest go into it. With a person or thing checked, only a person or thing can be kept." hidden>Combine selected...</button>
        <input id="entsearch" type="search" placeholder="filter by name..." oninput="renderEntityList()"
               title="Show only the names that contain this." style="flex:1;min-width:7rem">
      </div>
      <div class="type-chips" id="enttypes" role="group" aria-label="Filter by type"></div>
      <div class="ent-count" id="entcount"></div>
      <div class="ent-combine" id="entcombine" hidden></div>
      <div id="entlist"></div>
    </div>
    <aside class="entity-side" id="entitydetail"></aside>
  </div>
</section>
<section class="kpanel" id="kpanel-forgotten" hidden>
  <p class="hint">Deleting a memory hides it from search but keeps the record, so nothing is lost by accident. This is where those land. Permanent deletion is only possible from here, and only for memories that are already forgotten.</p>
  <div id="forgottenlist"></div>
  <h2 style="font-size:.95rem;margin-top:1.2rem">Replaced by a newer memory</h2>
  <p class="hint">When something new contradicts a memory, Memry takes the old one out of use and lists it here. That is a model's judgement, so it can be wrong. With undo you get the old memory back and the one that replaced it is forgotten. With keep both you get the old memory back and keep the new one too. A memory an update replaced (a value that changed, or a detail merged in) is listed too; its undo brings it back beside the newer one. So is a memory split into single facts; its undo brings it back and forgets the facts.</p>
  <div id="replacedlist"></div>
  <h2 style="font-size:.95rem;margin-top:1.2rem">Removed names</h2>
  <p class="hint">Removing a person or thing leaves the memories alone and puts the name here. Restoring one brings back its aliases, and the mentions and relations whose memories are still around.</p>
  <div id="retiredlist"></div>
  <h2 style="font-size:.95rem;margin-top:1.2rem">Merged names</h2>
  <p class="hint">When Memry or you merge two names into one, the one merged away is listed here with what decided it. Undo brings it back as it was, with its memories, and the two are kept apart from then on. A memory saved since stays with the name it was merged into, unless it calls it by the other name.</p>
  <div id="mergedlist"></div>
</section>
<section class="kpanel" id="kpanel-maintenance" hidden>
  <h2 style="font-size:.95rem;margin-top:.2rem">Needs you</h2>
  <p class="hint">Upkeep runs on its own. These are the calls it will not make for you: say yes or no and they are gone.</p>
  <div id="upkeepqueue"></div>
  <details id="upkeepauto" class="upkeep-auto">
    <summary>Done on its own <span class="cnt" id="upkeepsummary"></span></summary>
    <div id="upkeepwho"></div>
    <div id="upkeeplist"></div>
    <div class="bar" style="margin-top:.6rem"><button id="upkeeppause" onclick="togglePause()" title="stop every automatic pass until resumed">Pause automatic upkeep</button></div>
  </details>
</section>
</div></div>
<div class="modal" id="timemodal"><div class="sheet" style="width:min(96vw,46rem)">
<h2><button class="x" onclick="closeTimeline()" title="close">x</button><span id="timelinetitle">Timeline</span></h2>
<p class="hint" id="timelinehint">Every memory that says when the thing itself happens, newest first. Today opens near the top, with what is still ahead above it.</p>
<div class="timeline" id="timelinebody"></div>
</div></div>
</main><script>
// Auth rides the session cookie set at /login; no key to paste anymore.
const H = {'Content-Type':'application/json'};

async function api(path, opts={}){
  const r = await fetch(path,{headers:H,...opts});
  if(r.status===401){ location.href='/login'; throw new Error('unauthorized'); }
  return r.json();
}
function esc(s){return (s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
// The word the page uses for an entity type: a tag is stored as a "topic" entity.
function typeLabel(type){return type==='topic'?'tag':(type||'untyped')}
// A value passed to a handler inside a single-quoted onclick='...'.
// JSON.stringify alone is not enough there: an apostrophe in a tag like
// "mum's health" ended the attribute, so the button did nothing and threw.
// Escaped for the attribute, the browser decodes it back before the call runs.
function jsArg(v){return esc(JSON.stringify(v)).replace(/'/g,'&#39;')}
// Add form is opt-in, map is opt-out; the choice sticks per browser.
const panels={add:localStorage.getItem('memry_show_add')==='1',
              map:localStorage.getItem('memry_show_map')!=='0',
              filters:localStorage.getItem('memry_show_filters')==='1'};
function syncPanels(){
  document.getElementById('addpanel').hidden=!panels.add;
  document.getElementById('addbtn').setAttribute('aria-pressed',panels.add);
  document.getElementById('mapbtn').setAttribute('aria-pressed',panels.map);
  // Filters are collapsed by default; an active one is still shown as a dot on
  // the button, so a filter can never be silently applied behind a closed panel.
  document.getElementById('filterpanel').hidden=!panels.filters;
  document.getElementById('filterbtn').setAttribute('aria-pressed',panels.filters);
  drawMap();
}
function togglePanel(name){
  panels[name]=!panels[name];
  localStorage.setItem('memry_show_'+name,panels[name]?'1':'0');
  syncPanels();
}
let current=[],activeMapKey=null,haveMore=false,editingId=null,hoverMapKey=null,searchActive=false;
let hoverFocusTag=null,hoverFocusMix=0,hoverFadeStarted=0;
const HOVER_FADE_MS=500;
const moreBar=()=>haveMore
  ? '<div class="bar" id="morebar"><button onclick="loadAll(true)">Load more</button></div>' : '';
// `appendFrom` renders only the newly arrived tail. Rebuilding the whole list
// on every "load more" is quadratic: reaching 10k memories a hundred at a time
// would re-render half a million cards. Appending costs only what arrived.
// A sorted list, or one that gains a namespace or score column, is redrawn whole.
function render(items,appendFrom){
  current=items;drawMap();
  const el=document.getElementById('list');
  if(!items.length&&!haveMore){
    el.classList.remove('memtable');
    el.innerHTML='<div class="empty">'+(searchActive?'No memories match this search.':'No memories yet.')+'</div>';return;
  }
  const multiNs=new Set(items.map(m=>m.user_id||'')).size>1,scored=items.some(m=>m.score!==undefined);
  const reshaped=multiNs!==listMultiNs||scored!==listScored;
  listMultiNs=multiNs;listScored=scored;
  el.classList.add('memtable');el.style.setProperty('--memcols',memColumns());
  const card=m=>m.id===editingId?editCard(m):viewCard(m);
  if(appendFrom!==undefined&&appendFrom>0&&!memSort&&!reshaped){
    document.getElementById('morebar')?.remove();
    el.insertAdjacentHTML('beforeend',
      items.slice(appendFrom).map(card).join('')+moreBar());
    return;
  }
  el.innerHTML=memHead()+sortedMemories(items).map(card).join('')+moreBar();
}
function normalizedMemoryType(m){
  const type=String(m.memory_type||m.type||'semantic').toLowerCase();
  return ['semantic','procedural','episodic','working'].includes(type)?type:'semantic';
}
// One wording for what each memory type means. Every badge, the map legend and
// the timeline read it from here, so the four sentences cannot drift apart.
const MEMORY_TYPE_HELP={
  semantic:'A fact that holds for a while: who someone is, what you prefer, how something works.',
  episodic:'Something tied to a particular time: a meeting, a decision, an incident.',
  procedural:'How to do something, or a rule to follow: steps, conventions, instructions.',
  working:'A short-lived note for a task in progress. It fades fastest of the four.'
};
function memoryTypeBadge(m){
  const type=normalizedMemoryType(m);
  return `<span class="tag memory-type ${type}" title="${MEMORY_TYPE_HELP[type]}"><i class="type-symbol" aria-hidden="true"></i>${type}</span>`;
}
// When the fact itself happens, which is not the date the card already shows
// (that one is when it was recorded).
const WHEN_UNITS={yearly:'year',monthly:'month',weekly:'week',daily:'day'};
function occursText(m){
  const w=m.when;
  if(!w||!w.start)return'';
  const start=String(w.start).replace('T',' ');
  const next=m.next_occurrence?', next '+m.next_occurrence:'';
  if(w.recurrence){
    const unit=WHEN_UNITS[w.recurrence]||w.recurrence;
    if(w.recurrence==='daily')return'every day'+next;
    const anchor=start.startsWith('--')?start.slice(2):start.slice(5);
    return'every '+unit+' on '+anchor+next;
  }
  const span=w.end?start+' to '+String(w.end).replace('T',' '):start;
  return(m.next_occurrence?'happens ':'happened ')+span;
}
function whenChip(m){
  const text=occursText(m);
  return text?`<span class="tag when-chip" title="when this happens, not when it was saved">${esc(text)}</span>`:'';
}
// A thing the memory is about, a tag too, with its type as the Entities list
// names it. A click filters by it through the About filter.
function entityChip(entity){
  return `<button class="entity-chip" title="show the memories about ${esc(entity.name)}" onclick='filterByEntity(${jsArg(entity)})'>${esc(entity.name)} <span class="chip-type">${esc(typeLabel(entity.entity_type))}</span></button>`;
}
// ---- the memory list as a table ---------------------------------------------
// A header click sorts the rows loaded so far: first in the order that reads
// best (A to Z, newest, highest), a second click reverses it, a third goes
// back to the order the list came in (search rank, or newest saved first).
// The choice sticks per browser. A row with no value for the key goes last.
const MEM_SORT_KEY='memry_memory_sort';
const saidDate=m=>m.created_at||m.updated_at||'';
const MEM_SORTS={
  text:{first:1,value:m=>String(m.content||'').toLowerCase()},
  type:{first:1,value:m=>normalizedMemoryType(m)},
  said:{first:-1,value:m=>saidDate(m)||null},
  happened:{first:-1,value:m=>m.next_occurrence||(m.when&&m.when.start)||null},
  imp:{first:-1,value:m=>m.importance??0.5},
  score:{first:-1,value:m=>m.score??null}
};
let memSort=null,listMultiNs=false,listScored=false;
try{
  const saved=JSON.parse(localStorage.getItem(MEM_SORT_KEY)||'null');
  if(saved&&MEM_SORTS[saved.key]&&(saved.dir===1||saved.dir===-1))memSort=saved;
}catch(error){}
function sortedMemories(items){
  const sort=memSort&&MEM_SORTS[memSort.key];
  if(!sort)return items;
  return items.map((m,i)=>[m,sort.value(m),i]).sort((a,b)=>{
    if(a[1]===b[1])return a[2]-b[2];
    if(a[1]===null)return 1;
    if(b[1]===null)return -1;
    const order=typeof a[1]==='string'?a[1].localeCompare(b[1]):a[1]-b[1];
    return order*memSort.dir||a[2]-b[2];
  }).map(row=>row[0]);
}
function sortMemories(key){
  const first=MEM_SORTS[key].first;
  if(!memSort||memSort.key!==key)memSort={key,dir:first};
  else if(memSort.dir===first)memSort={key,dir:-first};
  else memSort=null;
  try{
    if(memSort)localStorage.setItem(MEM_SORT_KEY,JSON.stringify(memSort));
    else localStorage.removeItem(MEM_SORT_KEY);
  }catch(error){}
  render(current);
}
// The namespace column shows only when the rows come from more than one, the
// score column only for search results.
function memColumns(){
  return ['minmax(0,3fr)','minmax(0,1.2fr)','minmax(0,1fr)',listMultiNs?'minmax(4rem,.6fr)':'',
          '7.4rem','2.6rem',listScored?'3.2rem':'','3.4rem'].filter(Boolean).join(' ');
}
function memHead(){
  const th=(key,label,title)=>{
    const on=memSort&&memSort.key===key;
    return `<button class="msort${on?' on':''}" title="${title}" aria-pressed="${on?'true':'false'}" onclick="sortMemories('${key}')">${label}${on?(memSort.dir>0?' ↑':' ↓'):''}</button>`;
  };
  return `<div class="mhead">
   <div class="c-text">${th('text','Memory','sort by the text, A to Z')}${th('type','type','sort by memory type')}</div>
   <div class="c-ent">About</div><div class="c-tags">Tags</div>
   ${listMultiNs?'<div class="c-ns">Namespace</div>':''}
   <div class="c-date">${th('said','said','sort by the day it was said')}${th('happened','happened','sort by when the thing itself happens')}</div>
   <div class="c-imp">${th('imp','imp','sort by importance')}</div>
   ${listScored?`<div class="c-score">${th('score','score','sort by search score')}</div>`:''}
   <div class="c-act"></div></div>`;
}
function viewCard(m){
  const links=m.entity_links||[],said=saidDate(m),edited=m.updated_at||'';
  const saidTitle='said '+said.slice(0,10)+(edited&&edited.slice(0,10)!==said.slice(0,10)?', edited '+edited.slice(0,10):'');
  return `<div class="mrow">
   <div class="c-text"><div>${esc(m.content)}</div>
   <div class="meta">${memoryTypeBadge(m)}
   ${m.invalid_at?'<span style="color:var(--warn)">invalidated</span>':''}
   ${m.saving?'<span class="cnt" title="the edit is saved; entity links are being refreshed">saving...</span>':''}
   ${m.metadata&&m.metadata.pending_distillation&&!m.invalid_at?(m.metadata._enrichment?`<span title="The exact text is saved and searchable while background enrichment runs.">${esc(m.metadata._enrichment.status||'enrichment pending')}</span>`:`<button class="distill" onclick="distill('${m.id}')" title="Saved verbatim because extraction was skipped. Distill into discrete facts now.">not distilled ↻</button>`):''}</div></div>
   <div class="c-ent">${links.filter(link=>link.entity_type!==TAG_TYPE).map(entityChip).join('')}</div>
   <div class="c-tags">${links.filter(link=>link.entity_type===TAG_TYPE).map(entityChip).join('')}</div>
   ${listMultiNs?`<div class="c-ns">@${esc(m.user_id||'(no user)')}</div>`:''}
   <div class="c-date"><span title="${saidTitle}">${said.slice(0,10)}</span>${whenChip(m)}</div>
   <div class="c-imp" title="importance">${(m.importance??0.5).toFixed(2)}</div>
   ${listScored?`<div class="c-score" title="search score">${m.score!==undefined?m.score.toFixed(3):''}</div>`:''}
   <div class="c-act"><button class="edit" title="edit" onclick="startEdit('${m.id}')">✎</button><button class="del" title="forget" onclick="del('${m.id}')">✕</button></div></div>`;
}
function editCard(m){
  return `<div class="mem">
   <textarea id="edit-note">${esc(m.content)}</textarea>
   <div class="bar" style="margin-bottom:0">
     <input id="edit-cats" value="${esc((m.categories||[]).join(', '))}" placeholder="tags, comma separated (optional)" style="flex:1;min-width:8rem">
     <button class="primary" onclick="saveEdit('${m.id}')">Save</button>
     <button onclick="cancelEdit()">Cancel</button>
   </div></div>`;
}

// ---- galaxy map: memories grouped as entity planets ------------------------
// Planet size reflects how many memories mention an entity: a person, a thing,
// or, once its type is turned on, a tag. The small orbiting markers are those
// memories: circle = semantic, square = procedural, triangle = episodic,
// diamond = working. Links connect entities that the same memories mention.
const hashCode=s=>{let h=0;for(let i=0;i<s.length;i++)h=((h<<5)-h+s.charCodeAt(i))|0;return Math.abs(h)};
const mulberry=a=>()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
let mapVisible=true;
if('IntersectionObserver'in window){
  new IntersectionObserver(entries=>{
    mapVisible=entries.some(e=>e.isIntersecting);
    if(mapVisible&&!gRAF&&panels.map&&G&&!reducedMotion){
      gRAF=requestAnimationFrame(galaxyFrame);
    }
  },{rootMargin:'120px'}).observe(document.getElementById('mapwrap'));
}
let G=null,gRAF=0,gPulses=[],gMaxed=false;
const gStars=Array.from({length:230},(_,i)=>{const r=mulberry(i*2654435761+11);const k=r();
  return{x:r(),y:r(),s:.3+r()*1.4,a:.2+r()*.7,ph:r()*6.28,sp:.3+r()*.7,hue:k>.94?36:(k>.84?176:(k>.78?252:null)),big:r()>.965};});
const gDust=Array.from({length:150},(_,i)=>{const r=mulberry(i*97+5);
  return{a:r()*Math.PI*2,rad:0.12+r()*0.95,off:(r()-0.5)*0.3,s:0.35+r()*0.75,al:0.05+r()*0.10,teal:r()>0.8};});
const gTone=(n,dark)=>{const j=Math.round(((n.seed%1000)/1000-0.5)*12)/12;
  if(n.zone==='core')return{h:36+j*16,s:dark?95:80,l:dark?66:42};
  if(n.zone==='belt')return{h:172+j*34,s:dark?75:65,l:dark?60:36};
  return{h:248+j*40,s:dark?60:50,l:dark?74:44};};
const hsla=(c,a,dl)=>'hsla('+c.h+','+c.s+'%,'+Math.max(4,Math.min(96,c.l+(dl||0)))+'%,'+a+')';
const hexA=(hex,a)=>{const v=parseInt(hex.slice(1),16);return'rgba('+((v>>16)&255)+','+((v>>8)&255)+','+(v&255)+','+a+')'};
const MAX_IDLE_EDGES=400;
// Level of detail for big graphs. Above LOD_NODES planets the frame is drawn
// at half rate and orbit markers are kept for the core and the focused
// neighbourhood only; planets and the backdrop always come from cached
// sprites, so a thousand planets cost drawImage calls rather than a thousand
// gradients with blurred shadows.
const LOD_NODES=400,LOD_FRAME_MS=32;
// How many planets a ring carries before it reads as a clump. The rim is the
// widest ring, so it takes the most.
const PACK={core:4,belt:16,rim:22};
const gSprites=new Map();let gBackdrop=null,gLastFrame=0;
// Tags are the entity type "topic". The map reads them from the server only
// while their type is on, so a map without tags costs what it always did.
const TAG_TYPE='topic';
// the types a named thing can have (``models.NAMED_ENTITY_TYPES``)
const NAMED_TYPES=__NAMED_TYPES__;
let mapData=null,mapEntityTypes=null,mapLoadSeq=0;
function knownEntityTypes(){
  const types=new Set(mapData?mapData.entities.map(node=>node.entity_type||'untyped'):[]);
  types.add(TAG_TYPE);  // offered before any tag is loaded, so tags can be turned on
  return [...types].sort((a,b)=>typeLabel(a).localeCompare(typeLabel(b)));
}
function defaultEntityTypes(){
  return knownEntityTypes().filter(type=>type!=='concept'&&type!=='other'&&type!==TAG_TYPE);
}
function saveMapEntityTypes(){
  localStorage.setItem('memry_map_entity_types',JSON.stringify([...mapEntityTypes].sort()));
}
function savedMapEntityTypes(){
  try{
    const saved=JSON.parse(localStorage.getItem('memry_map_entity_types')||'null');
    return Array.isArray(saved)?saved:null;
  }catch(error){return null}
}
function initializeMapEntityTypes(){
  if(mapEntityTypes!==null)return;
  mapEntityTypes=new Set(savedMapEntityTypes()||defaultEntityTypes());
}
function mapWantsTags(){
  return mapEntityTypes!==null?mapEntityTypes.has(TAG_TYPE):(savedMapEntityTypes()||[]).includes(TAG_TYPE);
}
function mapDataPath(tags){return '/api/v1/map?kind='+(tags?'any':'named')}
function renderMapEntityTypes(){
  if(!mapData)return;
  initializeMapEntityTypes();
  const counts={};
  mapData.entities.forEach(node=>{
    const type=node.entity_type||'untyped';counts[type]=(counts[type]||0)+1;
  });
  // Until the tags are read their count is unknown, so none is shown.
  const count=type=>type===TAG_TYPE&&!mapData.withTags?'':(counts[type]||0);
  document.getElementById('mapEntityTypeOptions').innerHTML=knownEntityTypes().map(type=>
    '<label class="gx-type-option"'+(type===TAG_TYPE?' title="Draw each tag as a planet, linked to the people, things and tags its memories also mention."':'')+'>'
      +'<input type="checkbox" data-entity-type="'+esc(type)+'"'
      +(mapEntityTypes.has(type)?' checked':'')+'>'
      +'<span>'+esc(typeLabel(type))+'</span><span class="cnt">'+count(type)+'</span></label>'
  ).join('');
}
function toggleMapEntityType(type,checked){
  if(checked)mapEntityTypes.add(type);else mapEntityTypes.delete(type);
  if(activeMapKey&&G&&G.byKey[activeMapKey]&&G.byKey[activeMapKey].entityType===type){
    activeMapKey=null;clearMapEntityDetail();
  }
  saveMapEntityTypes();drawMap();
  // a load on its way without tags is overtaken by this one (``mapLoadSeq``)
  if(checked&&type===TAG_TYPE&&!mapData?.withTags)loadMapData();
}
function handleMapEntityTypeChange(event){
  const input=event.target;
  if(!input||!input.matches('input[data-entity-type]'))return;
  toggleMapEntityType(input.dataset.entityType,input.checked);
}
document.getElementById('mapEntityTypeOptions').addEventListener(
  'change',handleMapEntityTypeChange
);
function setMapEntityTypes(mode){
  const types=mode==='all'?knownEntityTypes():(mode==='none'?[]:defaultEntityTypes());
  mapEntityTypes=new Set(types);activeMapKey=null;clearMapEntityDetail();saveMapEntityTypes();
  renderMapEntityTypes();drawMap();
  if(mapEntityTypes.has(TAG_TYPE)&&!mapData?.withTags)loadMapData();
}
async function loadMapData(){
  if(knowledgeMapSuspended){mapData=null;return}
  const tags=mapWantsTags(),request=++mapLoadSeq;
  const data=await api(mapDataPath(tags));
  if(knowledgeMapSuspended){mapData=null;return}
  if(request!==mapLoadSeq)return;  // a later load answers for this one
  data.withTags=tags;mapData=data;
  if(mapEntityTypes===null)initializeMapEntityTypes();
  if(activeMapKey){
    const keys=new Set(data.entities.map(node=>node.key));
    if(!keys.has(activeMapKey)){activeMapKey=null;clearMapEntityDetail()}
  }
  renderMapEntityTypes();drawMap();
}
function memoryMarkerTypes(typeCounts,limit){
  const order=['semantic','procedural','episodic','working'];
  const entries=Object.entries(typeCounts||{}).sort((a,b)=>{
    const ai=order.indexOf(a[0]),bi=order.indexOf(b[0]);
    return(ai<0?99:ai)-(bi<0?99:bi)||a[0].localeCompare(b[0]);
  });
  const total=entries.reduce((sum,entry)=>sum+entry[1],0);
  if(!total||!limit)return[];
  return Array.from({length:limit},(_,index)=>{
    const target=(index+0.5)*total/limit;let cumulative=0;
    for(const [type,count] of entries){
      cumulative+=count;if(target<=cumulative)return type;
    }
    return entries[entries.length-1][0];
  });
}
// Where the rim ends. Two sigma below the mean is the starting point, but on a
// store with a long tail that leaves only the one-memory entities out on the
// rim while every two-memory one piles into the belt. So let the rim
// take the twos as well, least-linked first, because a node with few links
// belongs out at the edge and a well-connected one nearer the middle. Only as
// many twos move as leave the belt at least as dense as the rim, so the crowd
// is shared instead of handed over and neither ring becomes the clump. A belt
// that was never over-packed is left alone: a small store keeps the plain
// two-sigma split.
const RIM_PROMOTE=2;
function galaxyRimPromotions(source,isCore,start,degree){
  if(start>=RIM_PROMOTE)return new Set();
  const outer=source.filter(node=>!isCore(node.count));
  const rim=outer.filter(node=>node.count<=start).length,belt=outer.length-rim;
  if(belt<=PACK.belt)return new Set();
  const movable=outer.filter(node=>node.count>start&&node.count<=RIM_PROMOTE)
    .sort((a,b)=>(degree[a.key]||0)-(degree[b.key]||0)||a.label.localeCompare(b.label));
  const room=Math.max(0,Math.floor((PACK.rim*belt-PACK.belt*rim)/(PACK.rim+PACK.belt)));
  return new Set(movable.slice(0,room).map(node=>node.key));
}
function buildGalaxy(data){
  initializeMapEntityTypes();
  const source=data.entities.filter(node=>mapEntityTypes.has(node.entity_type||'untyped')
    &&(mapShowOwner||!node.owner));
  if(!source.length)return null;
  const rawEdges=data.entity_edges;
  // The rim needs to know how linked each node is before the zones are handed
  // out, so the degrees are counted here rather than off the drawn edges.
  const present=new Set(source.map(node=>node.key)),degree={};
  rawEdges.forEach(edge=>{
    if(!present.has(edge.a)||!present.has(edge.b))return;
    degree[edge.a]=(degree[edge.a]||0)+1;degree[edge.b]=(degree[edge.b]||0)+1;
  });
  const vals=source.map(node=>node.count);
  const mean=vals.reduce((a,b)=>a+b,0)/vals.length;
  const sd=Math.sqrt(vals.reduce((a,c)=>a+(c-mean)**2,0)/vals.length);
  const coreMin=mean+2*sd,maxC=Math.max(...vals);
  const fb=!vals.some(count=>count>=coreMin);
  const isCore=count=>fb?count===maxC:count>=coreMin;
  const rimStart=Math.max(1,mean-2*sd);
  const promoted=galaxyRimPromotions(source,isCore,rimStart,degree);
  const ZF={core:1.0,belt:1.28,rim:1.55};
  const nodes=source.map(raw=>{
    const zone=isCore(raw.count)?'core'
      :((raw.count<=rimStart||promoted.has(raw.key))?'rim':'belt');
    return{...raw,typeCounts:raw.type_counts||{},zone,
      entityType:raw.entity_type||'untyped',
      satTypes:memoryMarkerTypes(raw.type_counts||{},Math.min(raw.count,10)),
      radius:Math.min(34,(9+5*Math.sqrt(raw.count))*ZF[zone]),
      seed:hashCode(raw.key),h:0};
  }).sort((a,b)=>a.label.localeCompare(b.label));
  const index=new Map(nodes.map((node,i)=>[node.key,i]));
  const edges=rawEdges
    .filter(edge=>index.has(edge.a)&&index.has(edge.b))
    .map(edge=>({a:index.get(edge.a),b:index.get(edge.b),weight:Math.min(3,edge.weight)}))
    .sort((a,b)=>b.weight-a.weight||a.a-b.a||a.b-b.b);
  const neigh={},edgesByNode={};
  edges.forEach(edge=>{
    const a=nodes[edge.a].key,b=nodes[edge.b].key;
    (neigh[a]??=new Set()).add(b);(neigh[b]??=new Set()).add(a);
    (edgesByNode[a]??=[]).push(edge);(edgesByNode[b]??=[]).push(edge);
  });
  const BANDS={core:[0.02,0.16],belt:[0.30,0.62],rim:[0.66,0.99]};
  const PHASE={core:0,belt:0.7,rim:1.4},GOLDEN=2.399963229728653;
  for(const zone of['core','belt','rim']){
    const ring=nodes.filter(node=>node.zone===zone);
    ring.sort((a,b)=>b.count-a.count||a.label.localeCompare(b.label));
    const N=ring.length,lo=BANDS[zone][0],hi=BANDS[zone][1];
    const shrink=Math.max(0.4,Math.min(1,1/Math.sqrt(Math.max(1,N)/PACK[zone])));
    const dense=N>PACK[zone]*0.8;
    ring.forEach((node,k)=>{const rnd=mulberry(node.seed);
      node.radius*=shrink;
      if(zone==='core'){node.rFrac=N===1?0:0.13;node.ang=PHASE.core+k*(Math.PI*2/N);}
      else if(dense){node.rFrac=lo+(hi-lo)*Math.sqrt((k+0.5)/N);node.ang=PHASE[zone]+k*GOLDEN;}
      else{node.ang=PHASE[zone]+k*(Math.PI*2/N)+(rnd()-0.5)*0.22;node.rFrac=lo+(hi-lo)*(0.35+0.5*rnd());}});
  }
  return{
    nodes,edges,neigh,edgesByNode,idleEdges:edges.slice(0,MAX_IDLE_EDGES),
    byKey:Object.fromEntries(nodes.map(node=>[node.key,node])),fb,
    total:data.entity_memories??data.memories,lod:nodes.length>LOD_NODES,
  };
}
function displayedGalaxyEdges(graph,selected,hovered){
  if(selected)return graph.edgesByNode[selected.key]||[];
  if(!hovered)return graph.idleEdges;
  const displayed=[...graph.idleEdges],seen=new Set(displayed);
  for(const edge of graph.edgesByNode[hovered.key]||[]){
    if(!seen.has(edge)){seen.add(edge);displayed.push(edge)}
  }
  return displayed;
}
function drawMap(){
  const wrap=document.getElementById('mapwrap'),empty=document.getElementById('mapempty');
  const visible=panels.map&&!knowledgeMapSuspended&&mapData&&mapData.memories;
  wrap.hidden=!visible;syncMapEntityDetailVisibility();
  if(!visible){G=null;buildLayout();empty.hidden=true;if(gRAF){cancelAnimationFrame(gRAF);gRAF=0}return}
  G=buildGalaxy(mapData);sizeGalaxy();buildLayout();renderMapEntityTypes();
  empty.hidden=!!G;
  if(!G){
    empty.textContent='No entities match the selected types.';
    const canvas=document.getElementById('map'),ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
    if(gRAF){cancelAnimationFrame(gRAF);gRAF=0}return;
  }
  galaxyRead();
  if(reducedMotion)galaxyFrame(performance.now());
  else if(!gRAF)gRAF=requestAnimationFrame(galaxyFrame);
}function sizeGalaxy(){
  const wrap=document.getElementById('mapwrap'),canvas=document.getElementById('map');
  const big=document.fullscreenElement===wrap||gMaxed;
  let width,height;
  if(big){width=wrap.clientWidth;height=wrap.clientHeight;}
  else{width=Math.max(300,wrap.clientWidth-10);height=Math.max(380,Math.min(620,width*0.56));}
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  canvas.style.width=width+'px';canvas.style.height=height+'px';
  canvas.getContext('2d').setTransform(dpr,0,0,dpr,0,0);
  if(G){G.W=width;G.H=height;G.CX=width/2;G.CY=height/2;G.RX=width/2-46;G.RY=height/2-42;}
}
// The corner box at the top left: the picked or hovered entity, else how many
// entities, memories and groups the map holds.
function galaxyRead(){
  const readEl=document.getElementById('mapread');
  if(!G){readEl.classList.remove('on');return}
  const node=activeMapKey?G.byKey[activeMapKey]:(hoverMapKey?G.byKey[hoverMapKey]:null);
  if(node){
    const types=Object.entries(node.typeCounts).map(([type,count])=>count+' '+type).join(', ');
    const heading=node.label+' · '+typeLabel(node.entityType);
    readEl.innerHTML='<b>'+esc(heading)+'</b> · '+node.count+' memor'+(node.count===1?'y':'ies')
      +(types?' · '+types:'')+(node.part_count?' · '+node.part_count+' part'+(node.part_count===1?'':'s'):'')
      +(activeMapKey===node.key?' · filtering':'');
    readEl.classList.add('on');
    return;
  }
  const grouped=mapLayout!=='galaxy'&&L&&mapGrouped();
  const linkNote=grouped?' · '+L.big.length+(L.big.length===1?' group':' groups')
    :(mapLayout==='galaxy'&&G.edges.length?' · '+displayedGalaxyEdges(G,null,null).length+'/'+G.edges.length+' links shown':'');
  readEl.textContent=G.nodes.length+(G.nodes.length===1?' entity':' entities')+' · '+G.total+' linked memories'+linkNote
    +(G.fb&&mapLayout==='galaxy'?' · core = largest':'');
  readEl.classList.add('on');
}
// The static part of the scene (ground, nebulae, sun, dust band) is rendered
// once per size and theme and blitted every frame.
function galaxyBackdrop(W,H,dark,WARM,STAR,dpr){
  const key=[W,H,dark?1:0,WARM,STAR,dpr].join('|');
  if(gBackdrop&&gBackdrop.key===key)return gBackdrop;
  const layer=document.createElement('canvas');
  layer.width=Math.ceil(W*dpr);layer.height=Math.ceil(H*dpr);layer.key=key;
  const ctx=layer.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
  const CX=W/2,CY=H/2,Rm=Math.max(W/2-46,H/2-42);
  // deep space ground
  const g0=ctx.createRadialGradient(CX,CY-H*0.05,Rm*0.12,CX,CY,Rm*1.45);
  g0.addColorStop(0,dark?'#0b1020':'#f0f4f9');g0.addColorStop(1,dark?'#04060c':'#e3e9f2');
  ctx.fillStyle=g0;ctx.fillRect(0,0,W,H);
  // nebula washes + distant sunlight
  for(const wsh of[[W*0.22,H*0.2,Rm*1.0,252],[W*0.8,H*0.84,Rm*0.95,176],[W*0.62,H*0.2,Rm*0.7,318]]){
    const neb=ctx.createRadialGradient(wsh[0],wsh[1],0,wsh[0],wsh[1],wsh[2]);
    neb.addColorStop(0,`hsla(${wsh[3]},70%,${dark?55:70}%,${dark?0.09:0.11})`);
    neb.addColorStop(1,'transparent');
    ctx.fillStyle=neb;ctx.fillRect(0,0,W,H);
  }
  const sun=ctx.createRadialGradient(W*0.1,H*0.06,0,W*0.1,H*0.06,Rm*0.9);
  sun.addColorStop(0,hexA(WARM,0.10));sun.addColorStop(1,'transparent');
  ctx.fillStyle=sun;ctx.fillRect(0,0,W,H);
  // galactic dust band with stellar specks
  ctx.save();ctx.translate(CX,CY);ctx.rotate(-0.28);ctx.scale(1,0.34);
  const band=ctx.createRadialGradient(0,0,0,0,0,Rm*1.4);
  band.addColorStop(0,hexA(STAR,0.07));band.addColorStop(1,'transparent');
  ctx.fillStyle=band;ctx.beginPath();ctx.arc(0,0,Rm*1.4,0,Math.PI*2);ctx.fill();
  for(const d of gDust){
    ctx.globalAlpha=d.al*(dark?1:0.55);
    ctx.fillStyle=d.teal?`hsla(176,60%,${dark?70:40}%,1)`:STAR;
    ctx.beginPath();ctx.arc(Math.cos(d.a)*Rm*1.3*d.rad,Math.sin(d.a)*Rm*1.3*d.rad+d.off*Rm,d.s*2,0,Math.PI*2);ctx.fill();
  }
  ctx.globalAlpha=1;ctx.restore();
  gBackdrop=layer;return layer;
}
function drawPlanetCount(ctx,n,x,y,dark){
  ctx.font=`700 ${Math.max(8,Math.min(15,n.radius*0.55))}px ui-sans-serif,system-ui`;
  ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.shadowColor=dark?'rgba(0,0,0,0.7)':'rgba(255,255,255,0.8)';ctx.shadowBlur=4;
  ctx.fillStyle=dark?'#ffffff':'#0c1524';
  ctx.fillText(n.count,x,y+0.5);
  ctx.shadowBlur=0;
}
// A resting planet's disc, rim and count, pre-rendered once per look. Planets
// of one zone with the same count and hue step share a sprite.
function planetSprite(n,c,dark,dpr){
  const key=(dark?'d':'l')+dpr+'|'+n.radius.toFixed(1)+'|'+c.h.toFixed(2)+','+c.s+','+c.l+'|'+(n.radius>=9?n.count:'');
  let sprite=gSprites.get(key);
  if(sprite)return sprite;
  if(gSprites.size>1500)gSprites.clear();
  const pad=14,size=Math.ceil(n.radius+pad)*2,half=size/2;
  sprite=document.createElement('canvas');
  sprite.width=Math.ceil(size*dpr);sprite.height=Math.ceil(size*dpr);
  sprite.size=size;sprite.half=half;
  const sc=sprite.getContext('2d');sc.setTransform(dpr,0,0,dpr,0,0);
  sc.shadowColor=hsla(c,0.5,6);sc.shadowBlur=5*(dark?1:0.5);
  const body=sc.createRadialGradient(half,half,0,half,half,n.radius);
  body.addColorStop(0,hsla(c,1,3));body.addColorStop(0.8,hsla(c,1));body.addColorStop(1,hsla(c,1,-3));
  sc.fillStyle=body;sc.beginPath();sc.arc(half,half,n.radius,0,Math.PI*2);sc.fill();
  sc.shadowBlur=0;
  sc.strokeStyle=hsla(c,0.85,dark?16:-14);sc.lineWidth=1.2;
  sc.beginPath();sc.arc(half,half,n.radius,0,Math.PI*2);sc.stroke();
  if(n.radius>=9)drawPlanetCount(sc,n,half,half,dark);
  gSprites.set(key,sprite);return sprite;
}
function galaxyFrame(now){
  if(!G){gRAF=0;return}
  if(mapLayout!=='galaxy'&&L){layoutFrame(now);return}
  if(G.lod&&!reducedMotion&&now-gLastFrame<LOD_FRAME_MS){gRAF=requestAnimationFrame(galaxyFrame);return}
  gLastFrame=now;
  const canvas=document.getElementById('map'),ctx=canvas.getContext('2d');
  const W=G.W,H=G.H,RX=G.RX,RY=G.RY,Rm=Math.max(RX,RY),CX=G.CX,CY=G.CY,t=now;
  const dpr=window.devicePixelRatio||1;
  const rootStyle=getComputedStyle(document.documentElement);
  const bg=(rootStyle.getPropertyValue('--bg').trim()||'#0b0e14');
  const dark=parseInt(bg.slice(5,7)||'14',16)<120;
  const TEXT=rootStyle.getPropertyValue('--text').trim()||'#dbe4f0';
  const DIM=rootStyle.getPropertyValue('--dim').trim()||'#8494ab';
  const WARM=rootStyle.getPropertyValue('--warn').trim()||'#f0a35e';
  const STAR=dark?'#c9d6ea':'#33415c';
  if(hoverMapKey){hoverFocusTag=hoverMapKey;hoverFocusMix=1;hoverFadeStarted=0}
  else if(hoverFocusTag){
    hoverFocusMix=reducedMotion||!hoverFadeStarted?0:Math.max(0,1-(now-hoverFadeStarted)/HOVER_FADE_MS);
    if(!hoverFocusMix)hoverFocusTag=null;
  }
  const still=reducedMotion||!!hoverFocusTag||!!activeMapKey;
  ctx.clearRect(0,0,W,H);
  ctx.drawImage(galaxyBackdrop(W,H,dark,WARM,STAR,dpr),0,0,W,H);
  // starfield
  for(const s of gStars){
    const tw=reducedMotion?0.7:0.5+0.5*Math.sin(s.ph+t*0.00025*s.sp);
    ctx.globalAlpha=s.a*tw*(dark?0.9:0.5);
    ctx.fillStyle=s.hue?`hsla(${s.hue},80%,${dark?75:40}%,1)`:STAR;
    const x=s.x*W,y=s.y*H;
    ctx.fillRect(x,y,s.s,s.s);
    if(s.big){ctx.globalAlpha*=0.4;
      const halo=ctx.createRadialGradient(x,y,0,x,y,7);
      halo.addColorStop(0,hexA(STAR,0.5));halo.addColorStop(1,'transparent');
      ctx.fillStyle=halo;ctx.fillRect(x-7,y-7,14,14);}
  }
  ctx.globalAlpha=1;
  // gravity well + lens streak
  const well=ctx.createRadialGradient(CX,CY,0,CX,CY,Rm*0.30);
  well.addColorStop(0,hexA(WARM,0.11));well.addColorStop(1,'transparent');
  ctx.fillStyle=well;ctx.fillRect(CX-Rm*0.32,CY-Rm*0.32,Rm*0.64,Rm*0.64);
  const streak=ctx.createLinearGradient(CX-RX*0.9,CY,CX+RX*0.9,CY);
  streak.addColorStop(0,'transparent');streak.addColorStop(0.5,hexA(WARM,0.15));streak.addColorStop(1,'transparent');
  ctx.fillStyle=streak;ctx.fillRect(CX-RX*0.9,CY-1,RX*1.8,2);
  ctx.strokeStyle=hexA(WARM,0.45);ctx.lineWidth=0.9;
  ctx.beginPath();ctx.ellipse(CX,CY,RX*0.05,RY*0.05,0,0,Math.PI*2);ctx.stroke();
  // zone hairlines (elliptical)
  ctx.lineWidth=1.2;
  for(const fr of[0.28,0.72,0.99]){
    ctx.strokeStyle=hexA(DIM,0.4);
    ctx.beginPath();ctx.ellipse(CX,CY,RX*fr,RY*fr,0,0,Math.PI*2);ctx.stroke();
  }
  // positions + focus
  for(const n of G.nodes){
    n.ang+=still?0:0.00010*(n.zone==='core'?1:(n.zone==='belt'?-0.5:0.3));
    n.px=CX+n.rFrac*RX*Math.cos(n.ang);n.py=CY+n.rFrac*RY*Math.sin(n.ang);
  }
  const sel=activeMapKey?G.byKey[activeMapKey]:null;
  const hov=hoverFocusTag?G.byKey[hoverFocusTag]:null;
  const hoverMix=hov?hoverFocusMix:0;
  const focusEmph=(n,f)=>{
    if(!f||n===f)return 1;
    return(G.neigh[f.key]&&G.neigh[f.key].has(n.key))?0.92:0.16;
  };
  const emph=n=>{
    let A=focusEmph(n,sel);
    if(hov)A+=(focusEmph(n,hov)-A)*hoverMix;
    return A;
  };
  // At rest only the strongest links are drawn. Hover and selection both use
  // the complete per-node index, so focusing a node never hides its links.
  const displayedEdges=displayedGalaxyEdges(G,sel,hov);
  for(const e of displayedEdges){
    const na=G.nodes[e.a],nb=G.nodes[e.b];
    const p={x:na.px,y:na.py},q={x:nb.px,y:nb.py};
    const ca=gTone(na,dark),cb=gTone(nb,dark);
    const selTouches=!!sel&&(na===sel||nb===sel);
    let touchMix=selTouches?1:0;
    let A=selTouches?1:(sel?0.06:1);
    if(hov){
      const hovTouches=na===hov||nb===hov;
      A+=((hovTouches?1:0.06)-A)*hoverMix;
      touchMix+=((hovTouches?1:0)-touchMix)*hoverMix;
    }
    const mxp=(p.x+q.x)/2,myp=(p.y+q.y)/2;
    const cpx=mxp+(CX-mxp)*0.13,cpy=myp+(CY-myp)*0.13;
    const grad=ctx.createLinearGradient(p.x,p.y,q.x,q.y);
    grad.addColorStop(0,hsla(ca,1));grad.addColorStop(1,hsla(cb,1));
    if(dark)ctx.globalCompositeOperation='lighter';
    ctx.globalAlpha=(0.15+0.19*touchMix)*A*(dark?1:0.9);
    ctx.strokeStyle=grad;ctx.lineWidth=4.5+2.5*touchMix+e.weight*0.6;ctx.lineCap='round';
    ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.quadraticCurveTo(cpx,cpy,q.x,q.y);ctx.stroke();
    ctx.globalAlpha=(0.5+0.45*touchMix)*A;
    ctx.lineWidth=1.1+0.7*touchMix;
    ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.quadraticCurveTo(cpx,cpy,q.x,q.y);ctx.stroke();
    const sparkMix=selTouches&&(hov&&hov!==sel?1-hoverMix:1);
    if(sparkMix>0.01&&!reducedMotion){
      for(let i=0;i<2+e.weight;i++){
        const tt=((t*0.00022*(0.7+0.15*i))+i/(2+e.weight))%1;
        const u=1-tt;
        const sx=u*u*p.x+2*u*tt*cpx+tt*tt*q.x,sy=u*u*p.y+2*u*tt*cpy+tt*tt*q.y;
        const cc=tt<0.5?ca:cb;
        ctx.globalAlpha=0.9*sparkMix;
        const spark=ctx.createRadialGradient(sx,sy,0,sx,sy,4.5);
        spark.addColorStop(0,hsla(cc,0.95,18));spark.addColorStop(1,'transparent');
        ctx.fillStyle=spark;ctx.beginPath();ctx.arc(sx,sy,4.5,0,Math.PI*2);ctx.fill();
      }
    }
    ctx.globalCompositeOperation='source-over';
  }
  ctx.globalAlpha=1;
  // click pulses
  for(let i=gPulses.length-1;i>=0;i--){
    const pl=gPulses[i],age=(now-pl.start)/700;
    if(age>1){gPulses.splice(i,1);continue}
    ctx.globalAlpha=(1-age)*0.5;
    ctx.strokeStyle=hsla(pl.tone,1,10);ctx.lineWidth=1.5;
    ctx.beginPath();ctx.arc(pl.x,pl.y,pl.r+age*46,0,Math.PI*2);ctx.stroke();
  }
  ctx.globalAlpha=1;
  // Draw the hovered planet last so its disc and label are always in front.
  const planetOrder=hov?[...G.nodes.filter(node=>node!==hov),hov]:G.nodes;
  for(const n of planetOrder){
    const x=n.px,y=n.py,A=emph(n),c=gTone(n,dark);
    const glowTarget=Math.max(activeMapKey===n.key?1:0,n===hov?hoverMix:0);
    n.h+=(glowTarget-n.h)*(reducedMotion?1:0.14);
    ctx.globalAlpha=A;
    if(n.h>0.03){
      const len=n.radius*(2.4+1.0*n.h);
      for(const rot of[0,Math.PI/2]){
        const sx=Math.cos(rot),sy=Math.sin(rot);
        const sp=ctx.createLinearGradient(x-sx*len,y-sy*len,x+sx*len,y+sy*len);
        sp.addColorStop(0,'transparent');sp.addColorStop(0.5,hsla(c,0.55*n.h*A,15));sp.addColorStop(1,'transparent');
        ctx.strokeStyle=sp;ctx.lineWidth=0.8;
        ctx.beginPath();ctx.moveTo(x-sx*len,y-sy*len);ctx.lineTo(x+sx*len,y+sy*len);ctx.stroke();
      }
    }
    if(n.h>0.03){
      // A glowing planet is drawn live; every other planet is a cached sprite.
      ctx.shadowColor=hsla(c,0.5,6);ctx.shadowBlur=(5+5*n.h)*(dark?1:0.5);
      const body=ctx.createRadialGradient(x,y,0,x,y,n.radius);
      body.addColorStop(0,hsla(c,1,3));body.addColorStop(0.8,hsla(c,1));body.addColorStop(1,hsla(c,1,-3));
      ctx.fillStyle=body;
      ctx.beginPath();ctx.arc(x,y,n.radius,0,Math.PI*2);ctx.fill();
      ctx.shadowBlur=0;
      ctx.strokeStyle=hsla(c,0.85+0.15*n.h,dark?16:-14);ctx.lineWidth=1.2;
      ctx.beginPath();ctx.arc(x,y,n.radius,0,Math.PI*2);ctx.stroke();
      if(n.radius>=9){ctx.globalAlpha=Math.min(1,A+0.05);drawPlanetCount(ctx,n,x,y,dark);ctx.globalAlpha=A;}
    }else{
      const sprite=planetSprite(n,c,dark,dpr);
      ctx.drawImage(sprite,x-sprite.half,y-sprite.half,sprite.size,sprite.size);
    }
    const satelliteFocus=sel||hov;
    const focusedNeighbor=satelliteFocus&&(n===satelliteFocus
      ||(G.neigh[satelliteFocus.key]&&G.neigh[satelliteFocus.key].has(n.key)));
    // Big graphs keep orbit markers for the core and the focused neighbourhood.
    const showSatellites=satelliteFocus?focusedNeighbor:(G.lod?n.zone==='core':n.zone!=='rim');
    const satelliteTypes=showSatellites?n.satTypes:[];
    for(let i=0;i<satelliteTypes.length;i++){
      const angle=i/satelliteTypes.length*Math.PI*2-Math.PI/2+(reducedMotion?0:t*0.00008);
      const ds=1.55+(((n.seed>>3)+i*37)%10)/15;
      ctx.fillStyle=hsla(c,0.9*A,13);
      drawMemoryMarker(ctx,satelliteTypes[i],x+(n.radius+7)*Math.cos(angle),y+(n.radius+7)*Math.sin(angle),ds);
    }
    if(n===satelliteFocus&&n.parts&&n.parts.length){
      // The parts that belong to this planet, as labelled moons on one orbit.
      const moons=n.parts.slice(0,12),orbit=n.radius+26;
      ctx.strokeStyle=hsla(c,0.25*A,10);ctx.lineWidth=0.8;
      ctx.beginPath();ctx.arc(x,y,orbit,0,Math.PI*2);ctx.stroke();
      ctx.font='500 9px ui-sans-serif,system-ui';ctx.textBaseline='middle';
      moons.forEach((moon,i)=>{
        const angle=i/moons.length*Math.PI*2-Math.PI/2;
        const mx=x+orbit*Math.cos(angle),my=y+orbit*Math.sin(angle);
        ctx.fillStyle=hsla(c,0.95*A,14);
        ctx.beginPath();ctx.arc(mx,my,2.6,0,Math.PI*2);ctx.fill();
        const right=Math.cos(angle)>=0;
        ctx.textAlign=right?'left':'right';ctx.fillStyle=TEXT;
        const label=moon.label.length>22?moon.label.slice(0,21)+'...':moon.label;
        ctx.fillText(label,mx+(right?6:-6),my);
      });
    }
    if(activeMapKey===n.key){
      ctx.strokeStyle=hsla(c,0.95,18);ctx.lineWidth=1.3;
      ctx.beginPath();ctx.arc(x,y,n.radius+5,0,Math.PI*2);ctx.stroke();
    }
    const selLinked=sel&&(n===sel||(G.neigh[sel.key]&&G.neigh[sel.key].has(n.key)));
    const hovLinked=hov&&(n===hov||(G.neigh[hov.key]&&G.neigh[hov.key].has(n.key)));
    const lit=n.h>0.4||selLinked||(hovLinked&&hoverMix>0.04);
    if(n.radius>=19||n.h>0.05||lit){
      ctx.globalAlpha=Math.min(1,A+0.05);
      ctx.font='500 9.5px ui-sans-serif,system-ui';
      if('letterSpacing'in ctx)ctx.letterSpacing='1.5px';
      ctx.textAlign='center';ctx.textBaseline='top';
      const label=n.label.length>18?n.label.slice(0,17)+'…':n.label;
      const labelText=label.toUpperCase()+' · '+n.count,labelY=y+n.radius+8+3*n.h;
      ctx.fillStyle=lit?TEXT:hexA(DIM.length===7?DIM:'#8494ab',0.95);
      if(n===hov&&hoverMix>0.04){
        ctx.lineWidth=5;ctx.lineJoin='round';
        ctx.strokeStyle=dark?'rgba(4,6,12,0.94)':'rgba(245,247,250,0.96)';
        ctx.strokeText(labelText,x,labelY);
      }
      ctx.fillText(labelText,x,labelY);
      if('letterSpacing'in ctx)ctx.letterSpacing='0px';
    }
  }
  ctx.globalAlpha=1;
  // Only keep animating while the canvas is actually on screen. Scrolling a
  // long list pushes the map out of view, and redrawing every star and dust
  // particle at 60fps behind the viewport is what made scrolling stutter.
  if(!reducedMotion&&panels.map&&mapVisible)gRAF=requestAnimationFrame(galaxyFrame);
  else gRAF=0;
}
function drawMemoryMarker(ctx,type,x,y,size){
  ctx.beginPath();
  if(type==='procedural')ctx.rect(x-size,y-size,size*2,size*2);
  else if(type==='episodic'){
    ctx.moveTo(x,y-size*1.25);ctx.lineTo(x+size*1.1,y+size);ctx.lineTo(x-size*1.1,y+size);ctx.closePath();
  }else if(type==='working'){
    ctx.moveTo(x,y-size*1.3);ctx.lineTo(x+size*1.3,y);ctx.lineTo(x,y+size*1.3);ctx.lineTo(x-size*1.3,y);ctx.closePath();
  }else ctx.arc(x,y,size,0,Math.PI*2);
  ctx.fill();
}
// ---- map layouts: islands, heat core, lanes --------------------------------
// The same entities as the galaxy, placed by what they share instead of by how
// many memories they have, and every memory drawn as one marker inside its
// entity. Nothing is placed by hand. Groups come from which entities share
// memories (label propagation over the links) and a group is named after its
// largest entity. Positions and groups are kept between reloads, a new entity
// starts beside the one it is most linked to, and an entity changes group only
// when its links clearly point elsewhere, so the map a person has learned
// stays put while the store changes under it.
//   islands: a group sits together, its largest entities in the middle
//   heat:    distance from the middle is the time since the newest memory
//   lanes:   heat unrolled, one lane per group, the newest on the right
const MAP_LAYOUTS=['islands','heat','lanes','galaxy'];
let mapLayout='islands';
try{const saved=localStorage.getItem('memry_map_layout');if(MAP_LAYOUTS.includes(saved))mapLayout=saved}catch(error){}
// Whether a layout groups entities that share memories, per layout: lanes
// read best as one timeline, so they start without groups. And whether the
// owner, mentioned in most memories, is drawn at all.
// Two choices per layout: whether each entity is one disc of all its memories
// (bundled) or every memory is a marker of its own, and whether entities that
// share memories cluster (an island, a sector, a lane). Lanes start unbundled,
// a timeline of memories. And whether the owner, in most memories, is drawn.
let mapBundling={islands:true,heat:true,lanes:false};
let mapGrouping={islands:true,heat:true,lanes:true},mapShowOwner=true;
function savedLayoutChoice(key,into){
  try{
    const saved=JSON.parse(localStorage.getItem(key)||'null');
    if(saved&&typeof saved==='object')for(const layout of ['islands','heat','lanes'])
      if(typeof saved[layout]==='boolean')into[layout]=saved[layout];
  }catch(error){}
}
savedLayoutChoice('memry_map_bundling',mapBundling);savedLayoutChoice('memry_map_clusters',mapGrouping);
try{mapShowOwner=localStorage.getItem('memry_map_owner')!=='hidden'}catch(error){}
const mapGrouped=()=>mapLayout!=='galaxy'&&mapGrouping[mapLayout]!==false;
const mapBundled=()=>mapLayout==='galaxy'||mapBundling[mapLayout]!==false;
const UNBUNDLED_R=6;
function syncMapGroupControls(){
  const galaxy=mapLayout==='galaxy',note='The galaxy draws each entity as a planet in rings by how many memories mention it; it has neither choice.';
  const cluster=document.getElementById('mapGroupByLinks'),bundle=document.getElementById('mapBundleByEntity');
  cluster.checked=mapGrouped();cluster.disabled=galaxy;
  bundle.checked=mapBundled();bundle.disabled=galaxy;
  if(galaxy){cluster.closest('label').title=note;bundle.closest('label').title=note}
  document.getElementById('mapShowOwner').checked=mapShowOwner;
}
function setMapGrouping(on){
  if(mapLayout==='galaxy')return;
  mapGrouping[mapLayout]=on;
  try{localStorage.setItem('memry_map_clusters',JSON.stringify(mapGrouping))}catch(error){}
  if(L)L.targetsFor='';
  restartLayout();
}
function setMapBundling(on){
  if(mapLayout==='galaxy')return;
  mapBundling[mapLayout]=on;
  try{localStorage.setItem('memry_map_bundling',JSON.stringify(mapBundling))}catch(error){}
  applyBundling();restartLayout();
}
// An entity's radius: its disc of every memory, or a small ring
function applyBundling(){
  if(!L)return;
  const bundled=mapBundled();
  for(const node of L.nodes)node.lr=bundled?node.br:UNBUNDLED_R;
  L.targetsFor='';
}
function setMapShowOwner(on){
  mapShowOwner=on;
  try{localStorage.setItem('memry_map_owner',on?'shown':'hidden')}catch(error){}
  if(!on&&activeMapKey&&G&&G.byKey[activeMapKey]&&G.byKey[activeMapKey].owner)activeMapKey=null;
  drawMap();
}
function restartLayout(){
  if(L){L.frames=220;L.sig=''}
  if(G){
    galaxyRead();
    if(reducedMotion)galaxyFrame(performance.now());
    else if(!gRAF)gRAF=requestAnimationFrame(galaxyFrame);
  }
}
// The lanes end above the time axis, and the axis above the legend.
const LANE_TOP=44,LANE_BOTTOM=56;
const layoutPos=new Map(),layoutGroupOf=new Map();  // by node key, kept across rebuilds
let L=null;
const clampTo=(value,lo,hi)=>lo>hi?0:Math.max(lo,Math.min(hi,value));
const LAYOUT_AGES=[[1,'1 day'],[7,'1 week'],[30,'1 month'],[90,'3 months'],[365,'1 year'],[1095,'3 years']];
// The group of every node, as the key of the node the group grew from.
// ``prior`` holds the groups of an earlier build: with it only new nodes are
// placed and a known node moves only on a clear majority. The centre is the
// one entity linked to a third of the map or more (the person the store is
// about); it would pull every group into one, so it votes for nobody.
function layoutGroups(nodes,edges,prior){
  const index=new Map(nodes.map((node,i)=>[node.key,i])),links=nodes.map(()=>[]);
  for(const edge of edges){
    const a=index.get(edge.a),b=index.get(edge.b);
    if(a===undefined||b===undefined||a===b)continue;
    links[a].push([b,edge.weight]);links[b].push([a,edge.weight]);
  }
  let centre=-1;
  const wide=Math.max(4,(nodes.length-1)/3);
  nodes.forEach((node,i)=>{
    if(links[i].length>=wide&&(centre<0||links[i].length>links[centre].length))centre=i;
  });
  const label=nodes.map(node=>prior.get(node.key)||null);
  const best=i=>{
    const sum=new Map();
    for(const [j,weight] of links[i]){
      if(j===centre||!label[j])continue;
      sum.set(label[j],(sum.get(label[j])||0)+weight);
    }
    let top=null,weight=0;
    for(const [key,value] of sum)if(value>weight||(value===weight&&key<top)){top=key;weight=value}
    return{top,weight,own:label[i]?(sum.get(label[i])||0):0};
  };
  // Smallest first: the tail takes the group of its hub before the hub is
  // asked, so a hub is held in place by its own tail and two hubs that share
  // a few memories stay two groups.
  const order=nodes.map((_,i)=>i).filter(i=>i!==centre)
    .sort((a,b)=>nodes[a].count-nodes[b].count||(nodes[a].key<nodes[b].key?-1:1));
  if(!label.some(Boolean)){
    nodes.forEach((node,i)=>{label[i]=node.key});
    for(let round=0;round<20;round++){
      let changed=0;
      for(const i of order){
        const vote=best(i);
        if(vote.top&&vote.top!==label[i]&&vote.weight>vote.own){label[i]=vote.top;changed++}
      }
      if(!changed)break;
    }
  }else for(const i of order){
    const vote=best(i);
    if(!label[i])label[i]=vote.top||nodes[i].key;
    else if(vote.top&&vote.top!==label[i]&&vote.weight>1.5*vote.own+1)label[i]=vote.top;
  }
  if(centre>=0)label[centre]=best(centre).top||nodes[centre].key;
  return{label,centre,links};
}
function saveLayout(){
  for(const node of L.nodes)layoutPos.set(node.key,[node.lx,node.ly]);
  for(const group of L.groups)layoutPos.set('group:'+group.key,[group.x,group.y]);
}
function buildLayout(){
  if(L)saveLayout();
  if(!G){L=null;return}
  const nodes=G.nodes,W=G.W,H=G.H;
  const grouped=layoutGroups(nodes,mapData.entity_edges,layoutGroupOf);
  const centre=grouped.centre>=0?nodes[grouped.centre]:null;
  const total=nodes.reduce((sum,node)=>sum+node.count,0);
  // one marker per memory: the spacing that lets them all fit a quarter of the canvas
  const step=Math.min(4.2,Math.sqrt(0.25*W*H/(Math.PI*total))),dot=step/1.8;
  const now=Date.now(),groups=new Map();
  let oldest=30;
  nodes.forEach((node,i)=>{
    node.group=grouped.label[i];layoutGroupOf.set(node.key,node.group);
    node.br=Math.max(2.5,step*Math.sqrt(node.count)+dot);node.lr=node.br;
    const said=Date.parse(node.last_said||'');
    node.age=isNaN(said)?null:Math.max(0,(now-said)/864e5);
    if(node.age!==null)oldest=Math.max(oldest,node.age);
    node.u=(node.seed%9973)/9973;
    if(node===centre)return;
    let group=groups.get(node.group);
    if(!group){group={key:node.group,members:[],x:NaN,y:0,hr:0};groups.set(node.group,group)}
    group.members.push(node);node.g=group;
  });
  for(const group of groups.values()){
    group.hub=group.members.reduce((a,b)=>b.count>a.count?b:a);
    group.big=group.members.length>=4;
    group.area=group.members.reduce((sum,node)=>sum+node.lr*node.lr,0);
    group.R=Math.sqrt(group.area)*1.2+5;
    const kept=layoutPos.get('group:'+group.key);
    if(kept){group.x=kept[0];group.y=kept[1]}
  }
  const sorted=[...groups.values()].sort((a,b)=>b.R-a.R||(a.key<b.key?-1:1));
  const first=!nodes.some(node=>layoutPos.has(node.key));
  sorted.forEach((group,i)=>{
    if(!isNaN(group.x))return;
    if(first){group.x=Math.cos(i*2.4)*W*0.3;group.y=Math.sin(i*2.4)*H*0.3;return}
    const angle=(hashCode(group.key)%628)/100,reach=(centre?centre.lr:0)+group.R+20;
    group.x=Math.cos(angle)*reach;group.y=Math.sin(angle)*reach;
  });
  nodes.forEach((node,i)=>{
    const kept=layoutPos.get(node.key);
    if(kept){node.lx=kept[0];node.ly=kept[1];return}
    // a new entity starts beside the one it shares the most memories with
    let near=null,strongest=0;
    if(!first)for(const [j,weight] of grouped.links[i]){
      if(j!==grouped.centre&&weight>strongest&&layoutPos.has(nodes[j].key)){
        strongest=weight;near=layoutPos.get(nodes[j].key);
      }
    }
    const rnd=mulberry(node.seed+7);
    const base=near||(node.g?[node.g.x,node.g.y]:[0,0]),spread=near?8:(node.g?node.g.R:1);
    node.lx=base[0]+(rnd()-0.5)*spread;node.ly=base[1]+(rnd()-0.5)*spread;
  });
  // heat sectors and lanes: one per group of four or more, the rest share "other"
  const big=sorted.filter(group=>group.big).sort((a,b)=>a.key<b.key?-1:1);
  const slots=big.map(group=>(group.slot={name:group.hub.label,area:group.area}));
  const other={name:'other',area:0};
  for(const group of groups.values())if(!group.big){group.slot=other;other.area+=group.area}
  if(other.area||!slots.length)slots.push(other);
  const share=slot=>Math.pow(slot.area||1,0.7),sum=slots.reduce((a,slot)=>a+share(slot),0);
  const Rm=H/2-30,ax=Math.min(1.8,(W/2-16)/Rm);
  let angle=-Math.PI/2,y=LANE_TOP-H/2;
  const laneSpan=H-LANE_TOP-LANE_BOTTOM;
  for(const slot of slots){
    const part=share(slot)/sum;
    slot.a0=angle+0.03;slot.a1=angle+Math.PI*2*part-0.03;angle+=Math.PI*2*part;
    slot.y0=y;slot.y1=y+laneSpan*part;y=slot.y1;
  }
  // without groups: one sector, one lane, for every entity, and for islands
  // a sunflower spiral, the largest in the middle, with room for each label
  const flat={name:'',area:1,a0:-Math.PI/2,a1:Math.PI*1.5,y0:LANE_TOP-H/2,y1:H/2-LANE_BOTTOM};
  let filled=0;
  [...nodes].sort((a,b)=>(b===centre)-(a===centre)||b.count-a.count||(a.key<b.key?-1:1))
    .forEach((node,k)=>{
      const rad=k?Math.sqrt(filled)*1.05+node.lr:0,angle=k*2.39996;
      node.spiral=[Math.cos(angle)*rad*Math.min(1.6,W/H),Math.sin(angle)*rad];
      filled+=Math.pow(node.lr+14,2);
    });
  if(centre)centre.slot=(groups.get(centre.group)||{}).slot||slots[0];
  // every memory on its own, for the layouts without bundles: the entities
  // drawn that it mentions, its main one (the busiest that is not the owner)
  const now2=Date.now(),points=[],perPrimary=new Map();
  for(const raw of mapData.memory_points||[]){
    const ents=raw.entities.map(key=>G.byKey[key]).filter(Boolean);
    if(!ents.length)continue;
    const primary=ents.filter(node=>node!==centre).sort((a,b)=>b.count-a.count)[0]||ents[0];
    const said=Date.parse(raw.said||''),k=perPrimary.get(primary)||0;perPrimary.set(primary,k+1);
    const point={ents,primary,k,type:normalizedMemoryType({memory_type:raw.type}),
      age:isNaN(said)?null:Math.max(0,(now2-said)/864e5),u:(hashCode(raw.id)%9973)/9973};
    points.push(point);
    for(const node of ents)(node.points??=[]).push(point);
  }
  const counts=nodes.map(node=>node.count).sort((a,b)=>b-a),labelMin=counts[Math.min(counts.length-1,14)]||1;
  L={nodes,groups:[...groups.values()],big,slots,flat,centre,step,dot,points,labelMin,targetsFor:'',
    dots:step>=1.15&&total<=20000,Rm,ax,r0:(centre?centre.lr:8)+12,
    xl:-W/2+22,xr:W/2-30,logMax:Math.log1p(oldest),oldest,frames:first?0:180,sig:''};
  applyBundling();
  if(first){const settle=nodes.length<=600?220:70;for(let i=0;i<settle;i++)layoutTick()}
}
// Where a memory of its own sits in lanes and the heat core: at its own age,
// in the lane or sector of its main entity's cluster.
function pointTarget(point,grouped){
  const node=point.primary,slot=grouped?(node.g?node.g.slot:node.slot):L.flat;
  const f=point.age===null?1:Math.min(1,Math.log1p(point.age)/L.logMax);
  if(mapLayout==='heat'){
    const angle=slot.a0+point.u*(slot.a1-slot.a0),rad=L.r0+(L.Rm-L.r0)*f;
    return[Math.cos(angle)*rad*L.ax,Math.sin(angle)*rad];
  }
  return[L.xr-(L.xr-L.xl)*f,slot.y0+(0.1+0.8*point.u)*(slot.y1-slot.y0)];
}
// Lanes without bundles: one row of equal height per entity, its memories as
// markers along it on the day they were said, the entity said of most
// recently on top. With clusters, the rows of a cluster sit together under its
// name, the cluster said of most recently first and "other" last. More rows
// than fit scroll inside the map.
const ROW_GUTTER=150,ROW_HEAD=16;
function laneRows(grouped){
  const W=G.W,H=G.H,key=[grouped,W,H,L.nodes.length].join('|');
  if(L.rows&&L.rows.key===key)return L.rows;
  const age=node=>node.age===null||node.age===undefined?Infinity:node.age;
  const byRecent=(a,b)=>age(a)-age(b)||b.count-a.count||(a.label<b.label?-1:1);
  const newest=nodes=>Math.min(...nodes.map(age));
  const blocks=[];
  if(grouped){
    const bySlot=new Map();
    for(const node of L.nodes){
      const slot=node.g?node.g.slot:(node.slot||L.flat);
      if(!bySlot.has(slot))bySlot.set(slot,[]);
      bySlot.get(slot).push(node);
    }
    [...bySlot.entries()]
      .sort((a,b)=>(a[0].name==='other')-(b[0].name==='other')||newest(a[1])-newest(b[1]))
      .forEach(([slot,nodes])=>blocks.push({name:slot.name||'other',nodes:nodes.sort(byRecent)}));
  }else blocks.push({name:'',nodes:[...L.nodes].sort(byRecent)});
  const top=LANE_TOP-H/2,span=H-LANE_TOP-LANE_BOTTOM;
  const heads=blocks.filter(block=>block.name).length;
  const h=clampTo((span-heads*ROW_HEAD)/Math.max(1,L.nodes.length),14,28);
  const entries=[];let y=0;
  for(const block of blocks){
    if(block.name){entries.push({kind:'head',name:block.name,y,h:ROW_HEAD});y+=ROW_HEAD}
    block.nodes.forEach((node,i)=>{entries.push({kind:'row',node,y,h,odd:i%2===1});y+=h});
  }
  L.rows={key,entries,top,span,total:y,max:Math.max(0,y-span),xl:-W/2+ROW_GUTTER,xr:L.xr};
  L.rowScroll=clampTo(L.rowScroll||0,0,L.rows.max);
  return L.rows;
}
// The row under a point of the canvas (CSS pixels from its top left), if any.
function laneRowAt(y){
  const R=L&&L.rows;if(!R)return null;
  const local=y-G.H/2;
  if(local<R.top||local>R.top+R.span)return null;
  const at=local-R.top+(L.rowScroll||0);
  const entry=R.entries.find(item=>item.kind==='row'&&at>=item.y&&at<item.y+item.h);
  return entry?entry.node:null;
}
function drawLaneRows(ctx,o){
  const {W,H,TEXT,DIM,ACCENT,TYPE,haloText,marks,ageAt,grouped,sel,hov,hoverMix}=o;
  const R=laneRows(grouped),scroll=L.rowScroll||0,top=R.top,bottom=top+R.span;
  const timeX=age=>R.xr-(R.xr-R.xl)*(age===null?1:Math.min(1,ageAt(age)));
  ctx.lineWidth=1;ctx.strokeStyle=hexA(DIM,0.3);
  for(const mark of marks){
    const x=timeX(mark[0]);ctx.beginPath();ctx.moveTo(x,top-4);ctx.lineTo(x,bottom+4);ctx.stroke();
  }
  const focus=sel||(hov&&hoverMix>0.04?hov:null),size=Math.max(1.6,Math.min(3,L.dot));
  const byType=new Map();
  ctx.save();ctx.beginPath();ctx.rect(-W/2,top,W,R.span);ctx.clip();
  ctx.textBaseline='middle';ctx.font='500 10px ui-sans-serif,system-ui';
  if('letterSpacing'in ctx)ctx.letterSpacing='0.5px';
  for(const entry of R.entries){
    const y0=top+entry.y-scroll;
    if(y0+entry.h<top||y0>bottom)continue;
    const mid=y0+entry.h/2;
    ctx.globalAlpha=1;ctx.textAlign='left';
    if(entry.kind==='head'){
      ctx.strokeStyle=hexA(ACCENT,0.35);ctx.lineWidth=1;
      ctx.beginPath();ctx.moveTo(-W/2,y0+0.5);ctx.lineTo(W/2,y0+0.5);ctx.stroke();
      haloText(entry.name.toUpperCase(),-W/2+10,mid,ACCENT);continue;
    }
    const n=entry.node,isSel=activeMapKey===n.key,isHov=n===hov&&hoverMix>0.04;
    if(entry.odd||isSel||isHov){
      ctx.fillStyle=isSel?hexA(ACCENT,0.12):(isHov?hexA(TEXT,0.08):hexA(TEXT,0.025));
      ctx.fillRect(-W/2,y0,W,entry.h);
    }
    const label=n.label.length>19?n.label.slice(0,18)+'...':n.label;
    ctx.fillStyle=isSel?ACCENT:(!focus||n===focus||isHov?TEXT:DIM);
    ctx.fillText(label,-W/2+10,mid);
    ctx.fillStyle=DIM;ctx.textAlign='right';ctx.fillText(String(n.count),R.xl-10,mid);
    for(const point of n.points||[]){
      const lit=!focus||point.ents.includes(focus),kind=point.type+(lit?'':'~');
      if(!byType.has(kind))byType.set(kind,[]);
      byType.get(kind).push([timeX(point.age),mid+(point.u-0.5)*entry.h*0.5]);
    }
    n.px=ROW_GUTTER/2;n.py=H/2+mid;
  }
  for(const [kind,list] of byType){
    const dim=kind.endsWith('~'),type=dim?kind.slice(0,-1):kind;
    ctx.globalAlpha=dim?0.14:0.9;ctx.fillStyle=TYPE[type]||DIM;ctx.beginPath();
    for(const [x,y] of list)addMarkerPath(ctx,type,x,y,size);
    ctx.fill();
  }
  ctx.restore();ctx.globalAlpha=1;
  ctx.strokeStyle=hexA(DIM,0.25);ctx.beginPath();ctx.moveTo(R.xl-4,top);ctx.lineTo(R.xl-4,bottom);ctx.stroke();
  if(R.max>0){
    const thumb=Math.max(24,R.span*R.span/R.total),ty=top+(R.span-thumb)*(scroll/R.max);
    ctx.fillStyle=hexA(DIM,0.4);ctx.fillRect(W/2-6,ty,3,thumb);
  }
  ctx.textAlign='center';ctx.textBaseline='top';ctx.font='500 9.5px ui-sans-serif,system-ui';
  if('letterSpacing'in ctx)ctx.letterSpacing='1.5px';
  const axis=H/2-LANE_BOTTOM+8;
  for(const mark of marks)haloText(mark[1],timeX(mark[0]),axis,DIM);
  haloText('now',R.xr,axis,DIM);
  if('letterSpacing'in ctx)ctx.letterSpacing='0px';
}
// Unbundled lanes and heat: each memory's place, and each entity in the middle
// of its memories. Worked out once per layout and choice.
function unbundledTargets(grouped){
  const key=mapLayout+'|'+grouped;
  if(L.targetsFor===key)return;
  L.targetsFor=key;
  const sum=new Map();
  for(const point of L.points){
    point.t=pointTarget(point,grouped);
    for(const node of point.ents){
      const s=sum.get(node)||[0,0,0];s[0]+=point.t[0];s[1]+=point.t[1];s[2]++;sum.set(node,s);
    }
  }
  for(const node of L.nodes){const s=sum.get(node);node.ut=s?[s[0]/s[2],s[1]/s[2]]:null}
}
const layoutAgeF=node=>node.age===null?1:Math.min(1,Math.log1p(node.age)/L.logMax);
// One step: every entity eases toward its place in the current layout, then
// overlapping entities are pushed apart. Run for a few seconds after a change.
function layoutTick(){
  if(mapLayout==='lanes'&&!mapBundled())return;  // rows are placed, not moved
  const W=G.W,H=G.H,islands=mapLayout!=='heat'&&mapLayout!=='lanes',grouped=mapGrouped();
  const pinned=mapLayout==='lanes'?null:L.centre,cr=pinned?pinned.lr:0;
  if(islands&&grouped){
    const gs=L.groups,kx=0.006*Math.min(1,H/W*1.3),ky=0.006*Math.min(1,W/H);
    for(const group of gs){group.x-=group.x*kx;group.y-=group.y*ky}
    for(let i=0;i<gs.length;i++){
      const a=gs[i];
      if(pinned){const q=Math.hypot(a.x,a.y)||1,min=a.R+cr+6;if(q<min){a.x*=min/q;a.y*=min/q}}
      for(let j=i+1;j<gs.length;j++){
        const b=gs[j],dx=b.x-a.x,dy=b.y-a.y,q=Math.hypot(dx,dy)||1,min=a.R+b.R+6;
        if(q<min){const push=(min-q)/q*0.5;a.x-=dx*push;a.y-=dy*push;b.x+=dx*push;b.y+=dy*push}
      }
      a.x=clampTo(a.x,-W/2+a.R,W/2-a.R);a.y=clampTo(a.y,-H/2+a.R+26,H/2-a.R-22);
    }
  }
  for(const node of L.nodes){
    if(node===pinned){node.lx=0;node.ly=0;continue}
    let tx,ty,ease=0.09;
    if(islands&&grouped){tx=node.g.x;ty=node.g.y;ease=0.015+0.06*Math.min(1,node.lr/22)}
    else if(islands){tx=node.spiral[0];ty=node.spiral[1];ease=0.06}
    else if(!mapBundled()&&(unbundledTargets(grouped),node.ut)){tx=node.ut[0];ty=node.ut[1]}
    else{
      const slot=grouped?(node.g?node.g.slot:node.slot):L.flat,f=layoutAgeF(node);
      if(mapLayout==='heat'){
        const angle=slot.a0+node.u*(slot.a1-slot.a0),rad=L.r0+(L.Rm-L.r0)*f;
        tx=Math.cos(angle)*rad*L.ax;ty=Math.sin(angle)*rad;
      }else{tx=L.xr-(L.xr-L.xl)*f;ty=slot.y0+(0.14+0.72*node.u)*(slot.y1-slot.y0)}
    }
    node.lx+=(tx-node.lx)*ease;node.ly+=(ty-node.ly)*ease;
  }
  const ns=L.nodes,count=ns.length,passes=count>900?1:2;
  // islands without groups: room between entities for their labels
  const gap=islands&&!grouped?12:1.5;
  for(let pass=0;pass<passes;pass++)for(let i=0;i<count;i++){
    const a=ns[i];
    for(let j=i+1;j<count;j++){
      const b=ns[j],dx=b.lx-a.lx,dy=b.ly-a.ly,min=a.lr+b.lr+gap;
      if(dx>min||dx<-min||dy>min||dy<-min)continue;
      const q2=dx*dx+dy*dy;if(q2>=min*min)continue;
      const q=Math.sqrt(q2)||0.01,push=(min-q)/q;
      if(a===pinned){b.lx+=dx*push;b.ly+=dy*push}
      else if(b===pinned){a.lx-=dx*push;a.ly-=dy*push}
      else{a.lx-=dx*push*0.5;a.ly-=dy*push*0.5;b.lx+=dx*push*0.5;b.ly+=dy*push*0.5}
    }
  }
  for(const node of ns){
    if(node===pinned)continue;
    node.lx=clampTo(node.lx,-W/2+node.lr,W/2-node.lr);
    // in lanes an entity and its label stay between the top and the time axis
    node.ly=mapLayout==='lanes'?clampTo(node.ly,LANE_TOP-H/2+node.lr,H/2-LANE_BOTTOM-node.lr-12)
      :clampTo(node.ly,-H/2+node.lr,H/2-node.lr);
  }
  if(grouped)for(const group of L.big){
    let reach=0;
    for(const node of group.members)reach=Math.max(reach,Math.hypot(node.lx-group.x,node.ly-group.y)+node.lr);
    group.hr+=(reach+5-group.hr)*0.2;
  }
}
function addMarkerPath(ctx,type,x,y,size){
  if(size<1.3){ctx.rect(x-size,y-size,size*2,size*2);return}
  if(type==='procedural')ctx.rect(x-size,y-size,size*2,size*2);
  else if(type==='episodic'){
    ctx.moveTo(x,y-size*1.25);ctx.lineTo(x+size*1.1,y+size);ctx.lineTo(x-size*1.1,y+size);ctx.closePath();
  }else if(type==='working'){
    ctx.moveTo(x,y-size*1.3);ctx.lineTo(x+size*1.3,y);ctx.lineTo(x,y+size*1.3);ctx.lineTo(x-size*1.3,y);ctx.closePath();
  }else{ctx.moveTo(x+size,y);ctx.arc(x,y,size,0,Math.PI*2)}
}
function layoutFrame(now){
  const canvas=document.getElementById('map'),ctx=canvas.getContext('2d');
  const W=G.W,H=G.H,dpr=window.devicePixelRatio||1;
  const rootStyle=getComputedStyle(document.documentElement);
  const css=name=>rootStyle.getPropertyValue(name).trim();
  const bg=css('--bg')||'#0b0e14',dark=parseInt(bg.slice(5,7)||'14',16)<120;
  const TEXT=css('--text')||'#dbe4f0',DIM=css('--dim')||'#8494ab';
  const WARM=css('--warn')||'#f0a35e',ACCENT=css('--accent')||'#5eead4';
  const STAR=dark?'#c9d6ea':'#33415c';
  const TYPE={semantic:css('--semantic')||ACCENT,procedural:css('--procedural')||ACCENT,
    episodic:css('--episodic')||WARM,working:css('--working')||DIM};
  if(hoverMapKey){hoverFocusTag=hoverMapKey;hoverFocusMix=1;hoverFadeStarted=0}
  else if(hoverFocusTag){
    hoverFocusMix=reducedMotion||!hoverFadeStarted?0:Math.max(0,1-(now-hoverFadeStarted)/HOVER_FADE_MS);
    if(!hoverFocusMix)hoverFocusTag=null;
  }
  const next=()=>{gRAF=!reducedMotion&&panels.map&&mapVisible?requestAnimationFrame(galaxyFrame):0};
  if(reducedMotion)while(L.frames>0){layoutTick();L.frames--}
  const moving=L.frames>0;
  if(moving){layoutTick();L.frames--}
  // Nothing moved and nothing changed: keep the picture that is there.
  const grouped=mapGrouped(),bundled=mapBundled();
  const sig=[mapLayout,grouped,bundled,W,H,dark,hoverFocusTag,hoverFocusMix.toFixed(2),activeMapKey,L.rowScroll||0].join('|');
  if(!moving&&sig===L.sig&&!gPulses.length){next();return}
  L.sig=sig;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,W,H);
  ctx.drawImage(galaxyBackdrop(W,H,dark,WARM,STAR,dpr),0,0,W,H);
  ctx.save();ctx.translate(W/2,H/2);
  ctx.lineCap='round';ctx.lineJoin='round';
  const ageAt=days=>Math.log1p(days)/L.logMax,marks=LAYOUT_AGES.filter(mark=>mark[0]<L.oldest);
  const haloColor=dark?'rgba(4,6,12,0.9)':'rgba(245,247,250,0.94)';
  const haloText=(text,x,y,color)=>{
    ctx.lineWidth=4;ctx.strokeStyle=haloColor;ctx.strokeText(text,x,y);ctx.fillStyle=color;ctx.fillText(text,x,y);
  };
  if(mapLayout==='lanes'&&!bundled){
    const sel=activeMapKey?G.byKey[activeMapKey]:null,hov=hoverFocusTag?G.byKey[hoverFocusTag]:null;
    drawLaneRows(ctx,{W,H,TEXT,DIM,ACCENT,TYPE,haloText,marks,ageAt,grouped,sel,hov,
      hoverMix:hov?hoverFocusMix:0});
    ctx.restore();
    for(let i=gPulses.length-1;i>=0;i--){
      const pulse=gPulses[i],age=(now-pulse.start)/700;
      if(age>1){gPulses.splice(i,1);continue}
      ctx.globalAlpha=(1-age)*0.6;ctx.strokeStyle=ACCENT;ctx.lineWidth=1.5;
      ctx.beginPath();ctx.arc(pulse.x,pulse.y,8+age*30,0,Math.PI*2);ctx.stroke();
    }
    ctx.globalAlpha=1;next();return;
  }
  ctx.lineWidth=1;ctx.strokeStyle=hexA(DIM,0.3);
  if(mapLayout==='islands'){
    if(grouped){ctx.setLineDash([3,4]);
    for(const group of L.big){ctx.beginPath();ctx.arc(group.x,group.y,group.hr,0,Math.PI*2);ctx.stroke()}
    ctx.setLineDash([]);}
  }else if(mapLayout==='heat'){
    for(const mark of marks){
      const rad=L.r0+(L.Rm-L.r0)*ageAt(mark[0]);
      ctx.beginPath();ctx.ellipse(0,0,rad*L.ax,rad,0,0,Math.PI*2);ctx.stroke();
    }
    if(grouped)for(const slot of L.slots){
      const a=slot.a0-0.03;
      ctx.beginPath();ctx.moveTo(Math.cos(a)*L.r0*L.ax,Math.sin(a)*L.r0);
      ctx.lineTo(Math.cos(a)*L.Rm*L.ax,Math.sin(a)*L.Rm);ctx.stroke();
    }
  }else{
    for(const mark of marks){
      const x=L.xr-(L.xr-L.xl)*ageAt(mark[0]);
      ctx.beginPath();ctx.moveTo(x,LANE_TOP-4-H/2);ctx.lineTo(x,H/2-LANE_BOTTOM+4);ctx.stroke();
    }
    if(grouped)for(const slot of L.slots){ctx.beginPath();ctx.moveTo(-W/2,slot.y0);ctx.lineTo(W/2,slot.y0);ctx.stroke()}
  }
  const sel=activeMapKey?G.byKey[activeMapKey]:null;
  const hov=hoverFocusTag?G.byKey[hoverFocusTag]:null;
  const hoverMix=hov?hoverFocusMix:0;
  const linked=(n,f)=>!!f&&(n===f||(G.neigh[f.key]&&G.neigh[f.key].has(n.key)));
  const focusEmph=(n,f)=>!f?1:(n===f?1:(linked(n,f)?0.92:0.16));
  const emph=n=>{let A=focusEmph(n,sel);if(hov)A+=(focusEmph(n,hov)-A)*hoverMix;return A};
  // links are drawn for the selected and the hovered entity only
  for(const [focus,mix] of [[sel,1],[hov,hoverMix]]){
    if(!focus||mix<0.02)continue;
    for(const edge of G.edgesByNode[focus.key]||[]){
      const a=G.nodes[edge.a],b=G.nodes[edge.b];
      ctx.globalAlpha=(0.22+0.16*edge.weight)*mix;
      ctx.strokeStyle=focus===sel?ACCENT:TEXT;ctx.lineWidth=0.6+0.5*edge.weight;
      ctx.beginPath();ctx.moveTo(a.lx,a.ly);ctx.lineTo(b.lx,b.ly);ctx.stroke();
    }
  }
  ctx.globalAlpha=1;
  if(!bundled){
    // every memory a marker of its own; with an entity picked or hovered,
    // its memories stand out
    if(mapLayout!=='islands')unbundledTargets(grouped);
    const focus=sel||(hov&&hoverMix>0.04?hov:null),size=Math.max(1.5,L.dot);
    const byType=new Map();
    for(const point of L.points){
      let x,y;
      if(mapLayout==='islands'){
        x=0;y=0;for(const node of point.ents){x+=node.lx;y+=node.ly}
        x/=point.ents.length;y/=point.ents.length;
        const rad=UNBUNDLED_R+3+L.step*Math.sqrt(point.k+0.5),angle=point.k*2.39996;
        x+=Math.cos(angle)*rad;y+=Math.sin(angle)*rad;
      }else{x=point.t[0];y=point.t[1]}
      const lit=!focus||point.ents.includes(focus);
      const list=byType.get(point.type+(lit?'':'~'))||[];list.push([x,y]);byType.set(point.type+(lit?'':'~'),list);
    }
    for(const [key,list] of byType){
      const dim=key.endsWith('~'),type=dim?key.slice(0,-1):key;
      ctx.globalAlpha=dim?0.12:0.9;ctx.fillStyle=TYPE[type]||DIM;ctx.beginPath();
      for(const [x,y] of list)addMarkerPath(ctx,type,x,y,size);
      ctx.fill();
    }
    ctx.globalAlpha=1;
  }
  const order=hov?[...L.nodes.filter(node=>node!==hov),hov]:L.nodes;
  const labels=[];
  for(const n of order){
    const x=n.lx,y=n.ly,A=emph(n);
    n.px=W/2+x;n.py=H/2+y;
    ctx.globalAlpha=A;
    if(bundled){
      ctx.fillStyle=hexA(TEXT,n===L.centre?0.1:0.05);
      ctx.beginPath();ctx.arc(x,y,n.lr,0,Math.PI*2);ctx.fill();
    }
    if(!bundled){
      // a faint ring for the entity, its memories drawn on their own
      const ringLit=activeMapKey===n.key||(n===hov&&hoverMix>0.04);
      ctx.strokeStyle=hexA(TEXT,ringLit?0.6:0.14);ctx.lineWidth=1.1;
      ctx.beginPath();ctx.arc(x,y,n.lr-0.5,0,Math.PI*2);ctx.stroke();
    }else if(L.dots){
      // one marker per memory on a sunflower spiral, the types mixed by their share
      const types=n.dotTypes??=memoryMarkerTypes(n.typeCounts,n.count);
      for(const type of Object.keys(n.typeCounts)){
        ctx.beginPath();
        for(let i=0;i<types.length;i++){
          if(types[i]!==type)continue;
          const rad=L.step*Math.sqrt(i+0.5),angle=i*2.39996;
          addMarkerPath(ctx,type,x+Math.cos(angle)*rad,y+Math.sin(angle)*rad,L.dot);
        }
        ctx.fillStyle=TYPE[type]||DIM;ctx.fill();
      }
    }else{
      // too many memories for a marker each: a disc in the colour of its main type
      const main=Object.keys(n.typeCounts).sort((a,b)=>n.typeCounts[b]-n.typeCounts[a])[0];
      ctx.globalAlpha=A*0.8;ctx.fillStyle=TYPE[main]||DIM;
      ctx.beginPath();ctx.arc(x,y,Math.max(1.5,n.lr-1),0,Math.PI*2);ctx.fill();ctx.globalAlpha=A;
    }
    const isSel=activeMapKey===n.key,isHov=n===hov&&hoverMix>0.04;
    if(isSel||isHov){
      ctx.strokeStyle=isSel?ACCENT:TEXT;ctx.lineWidth=1.4;
      ctx.beginPath();ctx.arc(x,y,n.lr+2.5,0,Math.PI*2);ctx.stroke();
    }
    const lit=isSel||isHov||linked(n,sel)||(linked(n,hov)&&hoverMix>0.04);
    const big=bundled?n.lr>=13:n.count>=L.labelMin;
    if(big||n===L.centre||(grouped&&n.g&&n.g.big&&n.g.hub===n)||lit)labels.push([n,A,lit,isSel||isHov?2:(lit?1:0)]);
  }
  ctx.textAlign='center';ctx.textBaseline='top';
  ctx.font='500 9.5px ui-sans-serif,system-ui';
  if('letterSpacing'in ctx)ctx.letterSpacing='1.5px';
  // A label is drawn only where no label is yet: the selected and the hovered
  // entity first, then what they are linked to, then the rest, largest first.
  labels.sort((a,b)=>b[3]-a[3]||b[0].count-a[0].count||(a[0].key<b[0].key?-1:1));
  const placed=[];
  for(const [n,A,lit] of labels){
    const label=n.label.length>18?n.label.slice(0,17)+'...':n.label;
    const text=label.toUpperCase()+' · '+n.count,half=ctx.measureText(text).width/2+4;
    const x=clampTo(n.lx,-W/2+half,W/2-half),y=n.ly+n.lr+5;
    if(placed.some(box=>Math.abs(box[0]-x)<box[2]+half&&Math.abs(box[1]-y)<13))continue;
    placed.push([x,y,half]);
    ctx.globalAlpha=Math.min(1,A+0.05);
    haloText(text,x,y,lit?TEXT:DIM);
  }
  ctx.globalAlpha=1;
  // what the rings, sectors and lanes stand for
  if(mapLayout==='heat'){
    for(const mark of marks)haloText(mark[1],0,-(L.r0+(L.Rm-L.r0)*ageAt(mark[0]))-5,DIM);
    if(grouped)for(const slot of L.slots){
      const mid=(slot.a0+slot.a1)/2;
      haloText(slot.name.toUpperCase(),clampTo(Math.cos(mid)*L.Rm*L.ax*0.92,-W/2+70,W/2-70),
        clampTo(Math.sin(mid)*L.Rm*0.92,-H/2+44,H/2-40),ACCENT);
    }
  }else if(mapLayout==='lanes'){
    const axis=H/2-LANE_BOTTOM+8;
    for(const mark of marks)haloText(mark[1],L.xr-(L.xr-L.xl)*ageAt(mark[0]),axis,DIM);
    haloText('now',L.xr,axis,DIM);
    ctx.textAlign='left';
    if(grouped)for(const slot of L.slots)haloText(slot.name.toUpperCase(),-W/2+12,slot.y0+5,ACCENT);
  }
  if('letterSpacing'in ctx)ctx.letterSpacing='0px';
  ctx.restore();
  for(let i=gPulses.length-1;i>=0;i--){
    const pulse=gPulses[i],age=(now-pulse.start)/700;
    if(age>1){gPulses.splice(i,1);continue}
    ctx.globalAlpha=(1-age)*0.6;ctx.strokeStyle=ACCENT;ctx.lineWidth=1.5;
    ctx.beginPath();ctx.arc(pulse.x,pulse.y,pulse.r+age*30,0,Math.PI*2);ctx.stroke();
  }
  ctx.globalAlpha=1;
  next();
}
function syncMapLayoutButtons(){
  document.querySelectorAll('#mapLayouts button').forEach(button=>
    button.setAttribute('aria-pressed',String(button.dataset.layout===mapLayout)));
  syncMapGroupControls();
}
function setMapLayout(layout){
  if(!MAP_LAYOUTS.includes(layout))return;
  mapLayout=layout;
  try{localStorage.setItem('memry_map_layout',layout)}catch(error){}
  syncMapLayoutButtons();applyBundling();
  if(L){L.frames=220;L.sig=''}
  if(G){
    galaxyRead();
    if(reducedMotion)galaxyFrame(performance.now());
    else if(!gRAF)gRAF=requestAnimationFrame(galaxyFrame);
  }
}
document.getElementById('mapLayouts').addEventListener('click',event=>{
  const button=event.target.closest('button[data-layout]');
  if(button)setMapLayout(button.dataset.layout);
});
syncMapLayoutButtons();
function hitNode(event){
  if(!G)return null;
  const rect=document.getElementById('map').getBoundingClientRect();
  const x=event.clientX-rect.left,y=event.clientY-rect.top;
  if(mapLayout==='lanes'&&L&&!mapBundled())return laneRowAt(y);
  if(mapLayout!=='galaxy'&&L){
    let found=null;
    for(const node of G.nodes){
      const d=Math.hypot(node.px-x,node.py-y);
      if(d<Math.max(node.lr+3,8)&&(!found||node.lr<found.lr))found=node;
    }
    return found;
  }
  let best=null,bd=1e9;
  for(const node of G.nodes){
    const px=G.CX+node.rFrac*G.RX*Math.cos(node.ang),py=G.CY+node.rFrac*G.RY*Math.sin(node.ang);
    const d=Math.hypot(px-x,py-y);
    if(d<Math.max(node.radius+8,14)&&d<bd){bd=d;best=node}
  }
  return best;
}
let mapEntityDetailRequest=0;
// The panel of the entity last picked, from the map or from a chip on a
// memory, shown for as long as the About filter holds it, map open or not.
function syncMapEntityDetailVisibility(){
  const panel=document.getElementById('mapentitydetail'),id=panel.dataset.entityId;
  panel.hidden=!(id&&!knowledgeMapSuspended&&aboutPicks().some(option=>option.value===id));
}
function clearMapEntityDetail(){
  mapEntityDetailRequest++;
  const panel=document.getElementById('mapentitydetail');
  panel.hidden=true;panel.innerHTML='';delete panel.dataset.entityId;
}
function mapEntityTargetOptions(entityId){
  return (mapData?.entities||[])
    .filter(node=>node.entity_id&&node.entity_id!==entityId)
    .sort((a,b)=>a.label.localeCompare(b.label))
    .map(node=>`<option value="${esc(node.entity_id)}">${esc(node.label)} · ${esc(typeLabel(node.entity_type))}</option>`)
    .join('');
}
// What the page already knows of an entity (its name, type and how many
// memories mention it), from the map, the About list or the entities tab, so a
// panel can show its name and buttons before the server answers. The answer
// can take seconds: it writes the entity's description first when it is due.
function knownEntity(entityId){
  const node=(mapData?.entities||[]).find(candidate=>candidate.entity_id===entityId);
  if(node)return{id:entityId,name:node.label,entity_type:node.entity_type,memories:node.count};
  const row=aboutEntities.find(entity=>entity.id===entityId)||entityRows.find(entity=>entity.id===entityId);
  return row?{id:entityId,name:row.name,entity_type:row.entity_type,memories:row.memories||0}:null;
}
// The type of a named thing, chosen from the named types. A tag stays a tag.
function entityTypePicker(prefix,entityId,type){
  return `<div class="entity-duplicate" id="${prefix}typepicker" hidden>
    <select id="${prefix}typetarget" title="Choose what this entity is." onchange='changeEntityType(${JSON.stringify(entityId)},this.value)'>
      ${NAMED_TYPES.map(option=>`<option value="${esc(option)}"${option===type?' selected':''}>${esc(option)}</option>`).join('')}
    </select></div>`;
}
function entityTypeBadge(prefix,type){
  return `<span class="syn" id="${prefix}entitytype"${type?'':' hidden'}>${esc(typeLabel(type))}</span>`;
}
const DESCRIPTION_LOADING='<div class="hint">loading description...</div>';
function mapEntityPanelHtml(entityId,entity,aliases){
  const id=JSON.stringify(entityId),tag=entity.entity_type===TAG_TYPE;
  return `<h3><span id="mapentityname">${esc(entity.name)}</span> ${entityTypeBadge('map',entity.entity_type)}</h3>
      <div id="mapentityidentity">${aliases?entityIdentityBlock(entity,aliases):DESCRIPTION_LOADING}</div>
      <div class="entity-actions">
        <button class="act" onclick='openEntityTimeline("map",${id})' title="Every memory about this, in time order.">timeline</button>
        <button class="act" onclick='renameEntity(${id})' title="${renameTitle(tag)}">rename</button>
        ${tag?'':`<button class="act" onclick="togglePicker(this,'maptypepicker')" title="Change what this entity is: a person, an organization, a concept and so on.">change type...</button>
        <button class="act" onclick='addMapAlias(${id})' title="Add another name for this entity.">add alias</button>`}
        <button class="act" onclick="toggleDuplicatePicker(this)" title="Say this is the same as another entity, and combine the two.">is duplicate of...</button>
        ${tag?`<button class="act danger" onclick='deleteTagEntity(${id})' title="${DELETE_TAG_TITLE}">delete tag</button>`
          :`<button class="act danger" onclick='removeMapEntity(${id})' title="Remove this name. If more than one memory mentions it, it is kept as a tag on them.">not an entity</button>`}
      </div>
      ${tag?'':entityTypePicker('map',entityId,entity.entity_type)}
      <div class="entity-duplicate" id="mapduplicatepicker" hidden>
        <select id="mapduplicatetarget" onchange="document.getElementById('mapduplicatebtn').disabled=!this.value" title="Choose the entity this is a duplicate of.">
          <option value="">pick the one it duplicates...</option>${mapEntityTargetOptions(entityId)}
        </select>
        <button id="mapduplicatebtn" disabled onclick='mergeMapEntity(${id})' title="Combine this entity into the selected entity; memories are preserved.">Combine</button>
      </div>`;
}
// Show an entity's panel. ``known`` is what the caller knows of it (a chip
// knows its name and type); else ``knownEntity`` is asked.
async function showMapEntityDetail(entityId,known){
  const panel=document.getElementById('mapentitydetail'),request=++mapEntityDetailRequest;
  panel.dataset.entityId=entityId;
  const first=known||knownEntity(entityId);
  panel.innerHTML=first?mapEntityPanelHtml(entityId,first,null):'<div class="hint">loading entity...</div>';
  syncMapEntityDetailVisibility();
  try{
    const detail=await api('/api/v1/entities/'+encodeURIComponent(entityId));
    if(request!==mapEntityDetailRequest||panel.dataset.entityId!==entityId)return;
    const entity=detail.entity,aliases=detail.aliases||[],tag=entity.entity_type===TAG_TYPE;
    if(tag)rememberTag(entity);
    // the buttons drawn already stay, so a picker opened meanwhile stays open
    if(!first||(first.entity_type===TAG_TYPE)!==tag){panel.innerHTML=mapEntityPanelHtml(entityId,entity,aliases)}
    else{
      document.getElementById('mapentityname').textContent=entity.name;
      showEntityType('map',entity.entity_type);
      document.getElementById('mapentityidentity').innerHTML=entityIdentityBlock(entity,aliases);
    }
    syncMapEntityDetailVisibility();
  }catch(error){
    if(request===mapEntityDetailRequest){
      const identity=document.getElementById('mapentityidentity');
      if(identity)identity.innerHTML='<div class="hint">Could not load this entity.</div>';
      else panel.innerHTML='<div class="hint">Could not load this entity.</div>';
    }
  }
}
function showEntityType(prefix,type){
  const badge=document.getElementById(prefix+'entitytype');
  if(badge){badge.textContent=typeLabel(type);badge.hidden=!type}
  const select=document.getElementById(prefix+'typetarget');
  if(select&&type)select.value=type;
}
function togglePicker(button,pickerId){
  const picker=document.getElementById(pickerId);
  picker.hidden=!picker.hidden;
  button.setAttribute('aria-pressed',String(!picker.hidden));
  if(!picker.hidden)picker.querySelector('select')?.focus();
}
// The owner chose this type: it stays, whatever later mentions say.
async function changeEntityType(entityId,type){
  if(!type)return;
  const result=await api('/api/v1/entities/'+encodeURIComponent(entityId),
    {method:'PATCH',body:JSON.stringify({entity_type:type})});
  if(result.error){alert(result.error);return}
  const entity=result.entity;
  for(const [prefix,panelId] of [['map','mapentitydetail'],['knowledge','entitydetail']]){
    if(document.getElementById(panelId).dataset.entityId!==entityId)continue;
    showEntityType(prefix,entity.entity_type);
    const picker=document.getElementById(prefix+'typepicker');if(picker)picker.hidden=true;
    document.getElementById(panelId).querySelectorAll('button[aria-pressed="true"]').forEach(button=>{
      if((button.getAttribute('onclick')||'').includes('typepicker'))button.setAttribute('aria-pressed','false');
    });
  }
  const node=(mapData?.entities||[]).find(candidate=>candidate.entity_id===entityId);
  if(node)node.entity_type=entity.entity_type;
  await Promise.all([loadEntities(),loadSearchFilters()]);
  drawMap();await search();
}
// A rename can answer with another entity than the one renamed (a tag renamed
// to a name merged away lands in that name's survivor): the panels, the map
// selection and the entity filter then follow it to its id, and a panel is
// drawn again, since its buttons carry the id. Returns whether it moved.
function syncEntityIdentity(entityId,result){
  const entity=result.entity,aliases=result.aliases||[];
  const id=result.entity_id||entity.id||entityId,moved=id!==entityId;
  const mapPanel=document.getElementById('mapentitydetail');
  if(mapPanel.dataset.entityId===entityId){
    mapPanel.dataset.entityId=id;
    if(activeMapKey==='entity:'+entityId)activeMapKey='entity:'+id;
    const name=document.getElementById('mapentityname'),identity=document.getElementById('mapentityidentity');
    if(moved)showMapEntityDetail(id);
    else{if(name)name.textContent=entity.name;if(identity)identity.innerHTML=entityIdentityBlock(entity,aliases)}
  }
  const knowledgePanel=document.getElementById('entitydetail');
  if(knowledgePanel.dataset.entityId===entityId){
    knowledgePanel.dataset.entityId=id;
    const name=document.getElementById('knowledgeentityname'),identity=document.getElementById('knowledgeentityidentity');
    if(moved)openEntity(id);
    else{if(name)name.textContent=entity.name;if(identity)identity.innerHTML=entityIdentityBlock(entity,aliases)}
  }
  const mapNode=(mapData?.entities||[]).find(node=>node.entity_id===entityId);
  if(mapNode)mapNode.label=entity.name;
  const graphNode=G&&G.byKey['entity:'+entityId];if(graphNode)graphNode.label=entity.name;
  const options=[...document.getElementById('filter-about').options];
  const filterOption=options.find(option=>option.value===entityId);
  if(filterOption){
    filterOption.textContent=entity.name;
    // a tag is filtered by its name, which the rename just changed
    if(filterOption.dataset&&filterOption.dataset.tag)filterOption.dataset.tag=tagKey(entity);
    if(moved){
      const kept=options.find(option=>option.value===id);
      if(kept){kept.selected=kept.selected||filterOption.selected;filterOption.remove()}
      else filterOption.value=id;
    }
  }
  if(entity.entity_type===TAG_TYPE)rememberTag({...entity,id});
  knowledgeNames[id]=entity.name;galaxyRead();
  return moved;
}
// A tag is renamed on every memory filed under it, so the memory list and
// the About filter are read again after it.
async function renameEntity(entityId){
  const current=(mapData?.entities||[]).find(node=>node.entity_id===entityId)?.label||knowledgeNames[entityId]||'';
  const tag=entityId in tagNames;
  const entered=prompt(tag?`Rename tag "${current}" on every memory to:`:`Rename "${current}" to:`,current);
  const name=(entered||'').trim();if(!name||name===current)return;
  const result=await api('/api/v1/entities/'+encodeURIComponent(entityId),{method:'PATCH',body:JSON.stringify({name})});
  if(result.error){alert(result.error);return}
  const moved=syncEntityIdentity(entityId,result);
  await (moved?Promise.all([loadEntities(),loadMapData()]):loadEntities());
  if(tag){await loadSearchFilters();await search()}
}
async function addMapAlias(entityId){
  const current=(mapData?.entities||[]).find(node=>node.entity_id===entityId)?.label
    ||knowledgeNames[entityId]||'this entity';
  const alias=(prompt('Another name for "'+current+'":')||'').trim();if(!alias)return;
  const result=await api('/api/v1/entities/'+encodeURIComponent(entityId)+'/aliases',{method:'POST',body:JSON.stringify({alias})});
  if(result.error){alert(result.error);return}
  syncEntityIdentity(entityId,result);
  await loadEntities();
}
// The list of every other entity is long and only wanted once you have decided
// this name is a duplicate, so it stays folded until the button asks for it.
// ``panel`` is the id prefix: "map" under the map, "knowledge" on the entities page.
function toggleDuplicatePicker(button,panel='map'){
  const picker=document.getElementById(panel+'duplicatepicker');
  picker.hidden=!picker.hidden;
  button.setAttribute('aria-pressed',String(!picker.hidden));
  if(!picker.hidden)document.getElementById(panel+'duplicatetarget').focus();
}
async function refreshAfterMapEntityCleanup(){
  clearMapEntityDetail();activeMapKey=null;
  [...document.getElementById('filter-about').options].forEach(option=>option.selected=false);
  toggleClear();
  await Promise.all([loadMapData(),loadSearchFilters(),loadEntities()]);
  await search();
}
async function mergeMapEntity(entityId){
  const entityName=(mapData?.entities||[]).find(node=>node.entity_id===entityId)?.label||'this entity';
  const targetId=document.getElementById('mapduplicatetarget').value;if(!targetId)return;
  const target=mapData.entities.find(node=>node.entity_id===targetId);
  if(!target||!confirm(`Combine ${entityName} into ${target.label}? Memories and aliases will be preserved.`))return;
  await api('/api/v1/entities/merge',{method:'POST',body:JSON.stringify({keep_id:targetId,merge_id:entityId})});
  await refreshAfterMapEntityCleanup();
}
async function removeMapEntity(entityId){
  const node=(mapData?.entities||[]).find(candidate=>candidate.entity_id===entityId);
  if(!await confirmNotAnEntity(entityId,node?.label||'this entity',node?.count||0))return;
  await refreshAfterMapEntityCleanup();
}
// A click on a planet makes it the one pick of the About filter; a second
// click on it clears the filter again.
async function applyMapNodeFilter(node){
  const same=activeMapKey===node.key;
  const select=document.getElementById('filter-about');
  [...select.options].forEach(option=>option.selected=false);
  if(same){
    activeMapKey=null;clearMapEntityDetail();toggleClear();await search();return;
  }
  aboutOption(node.entity_id,node.label,node.entity_type).selected=true;activeMapKey=node.key;
  showMapEntityDetail(node.entity_id);
  // Keep the filter panel in its current state; the active dot still shows it.
  toggleClear();await search();galaxyRead();
}
document.getElementById('map').addEventListener('click',event=>{
  const node=hitNode(event);
  if(node){
    const rootStyle=getComputedStyle(document.documentElement);
    const dark=parseInt((rootStyle.getPropertyValue('--bg').trim()||'#0b0e14').slice(5,7)||'14',16)<120;
    if(mapLayout!=='galaxy'&&L)gPulses.push({x:node.px,y:node.py,r:node.lr,start:performance.now(),tone:gTone(node,dark)});
    else gPulses.push({x:G.CX+node.rFrac*G.RX*Math.cos(node.ang),y:G.CY+node.rFrac*G.RY*Math.sin(node.ang),
      r:node.radius,start:performance.now(),tone:gTone(node,dark)});
    applyMapNodeFilter(node).catch(()=>alert('Could not filter memories from the map.'));
  }
});function updateHover(key){
  if(key===hoverMapKey)return;
  hoverMapKey=key;
  if(key){hoverFocusTag=key;hoverFocusMix=1;hoverFadeStarted=0}
  else if(hoverFocusTag){
    hoverFadeStarted=performance.now();
    if(reducedMotion){hoverFocusTag=null;hoverFocusMix=0}
  }
  if(G){galaxyRead();if(reducedMotion)galaxyFrame(performance.now())}
}
document.getElementById('map').addEventListener('mousemove',event=>{
  const node=hitNode(event);
  event.target.style.cursor=node?'pointer':'default';
  updateHover(node?node.key:null);
});
document.getElementById('map').addEventListener('mouseleave',()=>updateHover(null));
// The rows of the lanes scroll inside the map; at either end the page scrolls.
document.getElementById('map').addEventListener('wheel',event=>{
  if(mapLayout!=='lanes'||!L||mapBundled()||!L.rows||!L.rows.max)return;
  const next=clampTo((L.rowScroll||0)+event.deltaY,0,L.rows.max);
  if(next===(L.rowScroll||0))return;
  event.preventDefault();L.rowScroll=next;L.sig='';
  if(reducedMotion)galaxyFrame(performance.now());
},{passive:false});
// Fullscreen: real API where allowed, CSS-maximize fallback otherwise.
function setMaxed(v){gMaxed=v;document.getElementById('mapwrap').classList.toggle('maxed',v);
  document.documentElement.style.overflow=v?'hidden':'';drawMap()}
document.getElementById('fsBtn').addEventListener('click',()=>{
  const wrap=document.getElementById('mapwrap');
  if(document.fullscreenElement){document.exitFullscreen();return}
  if(gMaxed){setMaxed(false);return}
  let p;try{p=wrap.requestFullscreen&&wrap.requestFullscreen();}catch(e){}
  if(p&&p.then)p.then(()=>{},()=>setMaxed(true));
  else if(!document.fullscreenElement)setMaxed(true);
});
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&gMaxed)setMaxed(false);});
document.addEventListener('fullscreenchange',()=>drawMap());
window.addEventListener('resize',()=>drawMap());
const PAGE=100; let offset=0;
// One click from a memory to everything about one of its things. This goes
// through the server-side filter, not a client-side hide, so the whole store
// is searched rather than the page already loaded.
function filterByEntity(entity){
  const option=aboutOption(entity.id,entity.name,entity.entity_type);
  option.selected=!option.selected;  // clicking an active chip removes it again
  // Reveal the panel, so a filter set from a chip is visible and clearable
  // rather than applied behind a collapsed row.
  if(option.selected&&!panels.filters)togglePanel('filters');
  const key='entity:'+entity.id;
  if(option.selected){
    // what the chip is about shows above the memories, and on the map
    activeMapKey=G&&G.byKey[key]?key:null;
    showMapEntityDetail(entity.id,{id:entity.id,name:entity.name,entity_type:entity.entity_type});
  }else if(document.getElementById('mapentitydetail').dataset.entityId===entity.id){
    activeMapKey=null;clearMapEntityDetail();
  }
  toggleClear();if(G)galaxyRead();
  search();
}
// -- the About filter: one list of people, things and tags -----------------
// A picked tag goes to the tag filter (``categories``), everything else to the
// entity filter. As the two filters always did, several picks of one kind
// match any of them, and a tag with a person or thing matches the memories
// that have both.
function aboutParams(options){
  const categories=[],entities=[];
  for(const option of options){
    if(option.dataset&&option.dataset.tag)categories.push(option.dataset.tag);
    else if(option.value)entities.push(option.value);
  }
  return {categories,entities};
}
const aboutPicks=()=>[...document.getElementById('filter-about').selectedOptions];
function searchFilters(){
  const about=aboutParams(aboutPicks());
  return {
    since:document.getElementById('filter-date').value,
    until:document.getElementById('filter-date-to').value,
    topics:about.categories,
    entities:about.entities
  };
}
function anyFilter(f){return !!(f.since||f.until||f.topics.length||f.entities.length)}
// The options, grouped by type with tags labelled "tag", names A to Z, and
// only what at least one memory is about. ``keep`` holds the ids picked.
function aboutOptions(entities,keep){
  const byType={};
  for(const entity of entities){
    if(entity.merged_into||!(entity.memories>0))continue;
    (byType[entity.entity_type||'untyped']??=[]).push(entity);
  }
  return Object.keys(byType).sort((a,b)=>typeLabel(a).localeCompare(typeLabel(b)))
    .map(type=>`<optgroup label="${esc(typeLabel(type))}" data-type="${esc(type)}">`
      +byType[type].sort((a,b)=>a.name.localeCompare(b.name)).map(entity=>
        `<option value="${esc(entity.id)}"${type===TAG_TYPE?` data-tag="${esc(tagKey(entity))}"`:''}`
        +`${keep.has(entity.id)?' selected':''}>${esc(entity.name)} (${entity.memories})</option>`).join('')
      +'</optgroup>').join('');
}
// The option of an entity picked from a memory card or the map, found by its
// id; one the list does not hold yet gets an option of its own.
function aboutOption(id,name,type){
  const select=document.getElementById('filter-about');
  let option=[...select.options].find(o=>o.value===id);
  if(!option){
    option=new Option(name,id);
    if(type===TAG_TYPE)option.dataset.tag=tagKey({name});
    select.add(option);
  }
  return option;
}
async function loadSearchFilters(){
  const select=document.getElementById('filter-about');
  // multi-select: keep every current choice across a reload, not just one
  const keep=new Set(aboutPicks().map(o=>o.value));
  const entities=await api('/api/v1/entities?limit=100000&kind=any');
  entities.forEach(rememberTag);aboutEntities=entities;
  select.innerHTML=aboutOptions(entities,keep);
  filterAboutOptions();toggleClear();
}
// The About list holds every person, thing and tag: the field above it keeps
// the names that contain what is typed, and the ones picked.
function filterAboutOptions(){
  const needle=(document.getElementById('filter-about-q').value||'').trim().toLowerCase();
  const select=document.getElementById('filter-about');
  for(const option of select.options){
    option.hidden=!!needle&&!option.selected&&!option.textContent.toLowerCase().includes(needle);
  }
  for(const group of select.querySelectorAll('optgroup')){
    group.hidden=![...group.children].some(option=>!option.hidden);
  }
}
async function loadAll(more){
  if(!more){offset=0;current=[];searchActive=false}
  const previous=current.length;
  const items=await api('/api/v1/memories?limit='+PAGE+'&offset='+offset);
  offset+=items.length; haveMore=items.length===PAGE;
  render(current.concat(items),more?previous:undefined);
}
async function search(){
  const q=document.getElementById('q').value.trim(),f=searchFilters();
  if(!q&&!anyFilter(f))return loadAll();
  const body={query:q,limit:100};
  // an open-ended range is still a range: one bound is enough
  if(f.since)body.since=f.since;
  if(f.until)body.until=f.until;
  if(f.topics.length)body.categories=f.topics;
  if(f.entities.length)body.entity_id=f.entities;
  const rs=await api('/api/v1/search',{method:'POST',body:JSON.stringify(body)});
  haveMore=false;searchActive=true;
  render(rs.map(r=>({...r.memory,score:r.score})));
}
function toggleClear(){
  const f=searchFilters(),on=anyFilter(f);
  document.getElementById('qclear').style.display =
    document.getElementById('q').value||on ? 'block' : 'none';
  document.getElementById('filterdot').hidden=!on;
  document.getElementById('filterbtn').classList.toggle('active',on);
  const picks=f.topics.length+f.entities.length;
  document.getElementById('aboutcount').textContent=picks?`(${picks})`:'';
  syncMapEntityDetailVisibility();
}
function clearSearch(){
  document.getElementById('q').value='';
  for(const id of['filter-date','filter-date-to'])document.getElementById(id).value='';
  [...document.getElementById('filter-about').options].forEach(o=>o.selected=false);
  activeMapKey=null;clearMapEntityDetail();toggleClear();loadAll();
}

// -- unified knowledge area -------------------------------------------------
let knowledgeNames={},aboutEntities=[];
let knowledgeMapSuspended=false,knowledgeMapWasOpen=false;
function suspendMapForKnowledge(){
  knowledgeMapWasOpen=panels.map;knowledgeMapSuspended=knowledgeMapWasOpen;
  if(!knowledgeMapSuspended)return;
  if(gRAF){cancelAnimationFrame(gRAF);gRAF=0}
  G=null;mapData=null;gPulses=[];hoverMapKey=null;
  document.getElementById('mapwrap').hidden=true;
  document.getElementById('mapentitydetail').hidden=true;
  const canvas=document.getElementById('map');canvas.width=1;canvas.height=1;
}
function resumeMapAfterKnowledge(){
  if(!knowledgeMapSuspended)return;
  const restore=knowledgeMapWasOpen&&panels.map;
  knowledgeMapSuspended=false;knowledgeMapWasOpen=false;
  if(restore)loadMapData();else drawMap();
}
function setKnowledgeOpen(open){
  const modal=document.getElementById('knowmodal'),wasOpen=modal.classList.contains('on');
  if(open&&!wasOpen)suspendMapForKnowledge();
  modal.classList.toggle('on',open);
  document.documentElement.classList.toggle('knowledge-open',open);
  document.body.classList.toggle('knowledge-open',open);
  if(!open&&wasOpen)resumeMapAfterKnowledge();
}
async function openKnowledge(tab='maintenance'){
  setKnowledgeOpen(true);
  showKnowledge(tab);
  await loadEntities();
}
function closeKnowledge(){setKnowledgeOpen(false)}
function openAbout(){
  document.getElementById('aboutmodal').classList.add('on');
  showAbout('how');
}
function closeAbout(){document.getElementById('aboutmodal').classList.remove('on')}
function showAbout(tab){
  for(const name of['how','words','server']){
    document.getElementById('apanel-'+name).hidden=name!==tab;
    document.getElementById('atab-'+name).setAttribute('aria-pressed',name===tab);
  }
  if(tab==='server'){renderServerInfo();loadAboutInfo()}
}
// -- About > This server: backups, footprint, response times, host ----------
function fmtBytes(n){
  if(n===null||n===undefined)return '';
  const units=['B','KB','MB','GB','TB'];let i=0;
  while(n>=1024&&i<units.length-1){n/=1024;i++}
  return (i?n.toFixed(1):String(n))+' '+units[i];
}
function fmtSpan(s){
  if(s===null||s===undefined)return '';
  s=Math.round(s);
  const d=Math.floor(s/86400),h=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);
  return d?`${d} d ${h} h`:h?`${h} h ${m} min`:`${m} min`;
}
function fmtWhen(iso){
  if(!iso)return '';
  const d=new Date(iso);
  return isNaN(d.getTime())?String(iso):d.toLocaleString();
}
function aboutSection(title,rows){
  const body=rows.filter(r=>r[1]!==undefined&&r[1]!==null&&r[1]!=='')
    .map(([k,v,note])=>`<div class="tagrow"><span class="name"><b>${esc(k)}</b>
      <div class="hint">${esc(String(v))}${note?'. '+esc(note):''}</div></span></div>`).join('');
  return body?`<h3 class="about-h">${esc(title)}</h3>`+body:'';
}
function renderAbout(a){
  if(!a||a.error)return '';
  if(a.scope!=='server')return aboutSection('Version',[['Memry',a.version]]);
  const b=a.backups||{},f=a.footprint||{},r=a.response_times||{},h=a.host||{};
  const ok=b.last_success,fail=b.last_failure;
  const failedSince=fail&&(!ok||new Date(fail.at)>new Date(ok.at));
  const off=ok&&ok.offsite;
  const backups=b.enabled?[
    ['Location',b.host_dir?b.host_dir+' on the host':b.dir,
      b.host_dir?'Seen as '+b.dir+' inside the container':'Outside the data directory, where Memry writes nothing else'],
    ['Cadence','daily at '+b.at+' ('+b.timezone+')'],
    ['Last good copy',ok?`${fmtWhen(ok.at)}, ${fmtBytes(ok.size)}, ${ok.verified?'verified':'not verified'}`:'none yet'],
    ['Last failure',failedSince?`${fmtWhen(fail.at)}: ${fail.error}`:'','The copy before it is kept'],
    ['Offsite copy',b.offsite?(off?(off.ok?'on, uploaded '+fmtWhen(off.at):'on, the last upload failed: '+off.error):'on'):'off',
      b.offsite?'':'Only the copy on this server, which does not survive losing its disk'],
  ]:[['Nightly copy','off','Set MEMRY_SNAPSHOT_DIR to a directory outside the data directory to keep one']];
  const footprint=[
    ['Database',f.db_bytes===null||f.db_bytes===undefined?'':fmtBytes(f.db_bytes)
      +(f.wal_bytes?' plus '+fmtBytes(f.wal_bytes)+' write-ahead log':'')],
    ['Accounts database',fmtBytes(f.auth_db_bytes)],
    ['Memories',`${f.memories_in_use??0} in use, ${f.memories_history??0} old versions, ${f.memories_forgotten??0} forgotten`],
    ['Entities',`${f.entities??0} people and things, ${f.tags??0} tags`],
    ['Raw messages',f.episodes],
    ['Disk free',f.disk_free_bytes===null||f.disk_free_bytes===undefined?'':fmtBytes(f.disk_free_bytes)+' of '+fmtBytes(f.disk_total_bytes),'On the data volume'],
  ];
  const timing=[
    ['Median and p95',r.count?`${r.median_ms} ms median, ${r.p95_ms} ms p95`:'no requests yet',
      r.count?`Time to the first byte over the last ${r.count} requests, /health left out`:''],
    ['Measured since',fmtWhen(h.started_at)],
  ];
  const host=[
    ['Hostname',h.hostname],
    ['Memry version',a.version],
    ['Python',h.python],
    ['Running for',fmtSpan(h.uptime_s),h.host_uptime_s?'The machine has been up '+fmtSpan(h.host_uptime_s):''],
    ['Models',[h.llm,h.embedder,h.decider].filter(Boolean).join(', '),'Text model, embeddings, decisions'],
  ];
  return aboutSection('Backups',backups)+aboutSection('Footprint',footprint)
    +aboutSection('Response time',timing)+aboutSection('Host',host);
}
async function loadAboutInfo(){
  const box=document.getElementById('aboutinfo');
  try{box.innerHTML=renderAbout(await api('/api/v1/about'))}
  catch(e){box.innerHTML=''}
}
function renderServerInfo(){
  const s=serverInfo||{};
  const rows=[
    ['Your memories',`${s.active_memories??0} active`
      +(s.forgotten_memories?`, ${s.forgotten_memories} forgotten`:'')],
    ['Raw messages stored',s.episodes],
    ['Language model',s.llm,'Reads your messages to split them into facts and decide what is new. Without one, messages are stored whole.'],
    ['Embeddings',s.embedder,'Turns text into numbers so search can match on meaning.'],
    ...(s.decider&&!String(s.decider).startsWith('none')
      ? [['Typed decisions',s.decider,'Answers yes/no and either/or questions, like whether two people with the same name are the same person. Returns how certain it is, which is what decides whether a merge happens on its own.']]
      : []),
    ['Automatic merges',
      (s.merge_gate>1 ? 'never on their own' : `above ${s.merge_gate} confidence`),
      (s.merge_gate>1
        ? 'No calibrated decision provider answers the "same person" question here, so no answer from a model merges two records: two records of one name are joined by rule, and every other proposed merge waits for you under Upkeep.'
        : 'A "same person" answer at least this sure merges two records without asking. Anything less sure waits for you under Upkeep.')],
    ['Storage',s.backend,'Everything lives in one file on this server.'],
  ];
  document.getElementById('serverinfo').innerHTML=rows
    .filter(r=>r[1]!==undefined&&r[1]!==null&&r[1]!=='')
    .map(([k,v,note])=>`<div class="tagrow"><span class="name"><b>${esc(k)}</b>
      <div class="hint">${esc(String(v))}${note?'. '+esc(note):''}</div></span></div>`)
    .join('')||'<div class="empty">No server details available.</div>';
}
function showKnowledge(tab){
  for(const name of['entities','forgotten','maintenance']){
    document.getElementById('kpanel-'+name).hidden=name!==tab;
    document.getElementById('ktab-'+name).setAttribute('aria-pressed',name===tab);
  }
  if(tab==='maintenance')loadUpkeep();
  if(tab==='forgotten'){loadForgotten();loadReplaced();loadRetiredEntities();loadMerges()}
}

// -- forgotten: deleted, but still recoverable until purged -----------------
async function loadForgotten(){
  const rows=await api('/api/v1/memories/forgotten');
  const el=document.getElementById('forgottenlist');
  if(!rows.length){el.innerHTML='<div class="empty">Nothing forgotten.</div>';return}
  el.innerHTML=rows.map(row=>`<div class="tagrow"><span class="name">
    ${esc(row.memory.content)}
    <div class="hint">forgotten ${esc((row.forgotten_at||'').slice(0,10))} · ${esc(row.trigger||row.reason||'')}</div></span>
    <button class="act" title="bring this memory back into search"
      onclick='unforgetMemory(${JSON.stringify(row.memory.id)})'>restore</button>
    <button class="act del" title="delete permanently - this cannot be undone"
      onclick='purgeMemory(${JSON.stringify(row.memory.id)})'>delete for good</button></div>`).join('');
}
async function unforgetMemory(id){
  const result=await api('/api/v1/memories/'+encodeURIComponent(id)+'/unforget',
    {method:'POST',body:'{}'});
  if(result.error){alert(result.error);return}
  await Promise.all([loadForgotten(),loadStats(),loadMapData()]);
  loadAll();
}
async function purgeMemory(id){
  if(!confirm('Permanently delete this memory? This cannot be undone.'))return;
  const result=await api('/api/v1/memories/'+encodeURIComponent(id)+'/purge',
    {method:'POST',body:'{}'});
  if(result.error){alert(result.error);return}
  await Promise.all([loadForgotten(),loadStats()]);
}
// -- replaced: a contradiction took these out of use, which can be undone ---
async function loadReplaced(){
  const el=document.getElementById('replacedlist');
  if(!el)return;
  const rows=await api('/api/v1/memories/replaced');
  if(!rows.length){el.innerHTML='<div class="empty">Nothing was replaced.</div>';return}
  el.innerHTML=rows.map(row=>`<div class="tagrow"><span class="name">
    ${esc(row.memory.content)}
    <div class="hint">${row.split?`split ${esc((row.replaced_at||'').slice(0,10))} into ${row.parts.length} facts: ${row.parts.map(p=>esc(p.content)).join(' | ')}`:`replaced ${esc((row.replaced_at||'').slice(0,10))}${row.actor==='user'?' by you':''} with: ${esc(row.replacement?row.replacement.content:'a memory that no longer exists')}`}</div>
    ${row.reason?`<div class="hint">${esc(row.reason)}</div>`:''}</span>
    ${row.split?`<button class="act" title="bring this memory back and forget the facts it was split into"
      onclick='undoReplacement(${JSON.stringify(row.memory.id)},false)'>undo</button>`:row.contradiction===false?`<button class="act" title="bring this memory back beside the newer one, which updated it"
      onclick='undoReplacement(${JSON.stringify(row.memory.id)},true)'>undo</button>`:`<button class="act" title="bring this memory back and forget the one that replaced it"
      onclick='undoReplacement(${JSON.stringify(row.memory.id)},false)'>undo</button>
    <button class="act" title="bring this memory back and keep the newer one too"
      onclick='undoReplacement(${JSON.stringify(row.memory.id)},true)'>keep both</button>`}</div>`).join('');
}
async function undoReplacement(id,keepNew){
  const result=await api('/api/v1/memories/'+encodeURIComponent(id)+'/undo-replacement',
    {method:'POST',body:JSON.stringify({keep_new:keepNew})});
  if(result.error){alert(result.error);return}
  await Promise.all([loadReplaced(),loadForgotten(),loadStats(),loadMapData()]);
  loadAll();
}
// -- removed names: entities are retired, never deleted outright ------------
async function loadRetiredEntities(){
  const rows=await api('/api/v1/entities/retired');
  const el=document.getElementById('retiredlist');
  if(!el)return;
  if(!rows.length){el.innerHTML='<div class="empty">No removed names.</div>';return}
  el.innerHTML=rows.map(row=>`<div class="tagrow"><span class="name">
    ${esc(row.name)}
    <div class="hint">${esc(row.entity_type?typeLabel(row.entity_type):'no type')}
      · removed ${esc((row.retired_at||'').slice(0,10))}${row.reason?' · '+esc(row.reason):''}</div></span>
    <button class="act" title="bring this name back, with the evidence that still exists"
      onclick='restoreEntity(${JSON.stringify(row.entity_id)})'>restore</button></div>`).join('');
}
async function restoreEntity(id){
  const result=await api('/api/v1/entities/restore',
    {method:'POST',body:JSON.stringify({ids:[id]})});
  if(result.error){alert(result.error);return}
  if(!result.restored){alert('That name could not be restored.');return}
  await Promise.all([loadRetiredEntities(),loadEntities(),loadStats(),loadMapData()]);
}
// -- merged names: a merge can be taken back ---------------------------------
async function loadMerges(){
  const rows=await api('/api/v1/entities/merges');
  const el=document.getElementById('mergedlist');
  if(!el)return;
  if(!rows.length){el.innerHTML='<div class="empty">No merged names.</div>';return}
  el.innerHTML=rows.map(row=>`<div class="tagrow"><span class="name">
    ${esc(row.name||'')} <span class="hint">into</span> ${esc(row.keep_name||'')}
    <div class="hint">merged ${esc((row.merged_at||'').slice(0,10))}${row.decided?' · '+esc(row.decided):''}</div></span>
    <button class="act" title="take the merge back: both names as they were, kept apart from then on"
      onclick='undoMerge(${JSON.stringify(row.entity_id)})'>undo</button></div>`).join('');
}
async function undoMerge(id){
  const result=await api('/api/v1/entities/unmerge',
    {method:'POST',body:JSON.stringify({ids:[id]})});
  if(result.error){alert(result.error);return}
  if(!result.undone){alert(Object.values(result.refused||{})[0]||'That merge could not be undone.');return}
  await Promise.all([loadMerges(),loadEntities(),loadStats(),loadMapData()]);
}

// -- upkeep: runs on its own; the queue is what it will not decide for you --
// Running a pass and being told nothing is what makes background maintenance
// feel like something happening to you. Say what it changed, in words.
const PASS_WORDS={
  scored:n=>`scored ${n} ${n===1?'memory':'memories'}`,
  confirmed:n=>`merged ${n} duplicate ${n===1?'entity':'entities'}`,
  rejected:n=>`kept ${n} apart`,
  kept:n=>`left ${n} for you to decide`,
  purged:n=>`removed ${n} unreferenced ${n===1?'entity':'entities'}`,
  junk_removed:n=>`removed ${n} ${n===1?'name that was':'names that were'} not an entity`,
  proposed:n=>`proposed ${n} merge${n===1?'':'s'}`,
  merged:n=>`merged ${n} ${n===1?'group':'groups'}`,
  judged:n=>`judged ${n} ${n===1?'group':'groups'}`,
  homes_changed:n=>`filed ${n} ${n===1?'part':'parts'} under a home`,
  screened:n=>`looked at ${n} ${n===1?'name':'names'}`,
  reviewed:n=>`reviewed ${n} ${n===1?'name':'names'}`,
  queued:n=>`left ${n} for you`,
  skipped:n=>`could not judge ${n}`,
  removed:n=>`removed ${n}`,
  typed:n=>`typed ${n} ${n===1?'name':'names'}`,
};
function describePass(result){
  if(!result||typeof result!=='object')return 'done';
  if(result.ran===false)return `not run: ${result.reason||'this pass is off'}`;
  const parts=[];
  for(const [key,word] of Object.entries(PASS_WORDS)){
    const n=result[key];
    if(typeof n==='number'&&n>0)parts.push(word(n));
  }
  if(!parts.length)return 'nothing needed changing';
  return parts.join(', ');
}
const whenText=iso=>iso?String(iso).slice(0,16).replace('T',' '):'';
// The queue is an inbox: one section at a time, one explanation per section,
// and rows that carry only what the decision needs. The long list of names the
// model judged is a checklist with one apply, never one row per name.
const QUEUE_SECTIONS=[
  {kind:'conflict',label:'Contradictions',
   ask:'Something new contradicts a memory you already have, and Memry did not replace it without asking you. Each row says why. Both memories are in use until you say which is right.'},
  {kind:'proposal',label:'Entities',
   ask:'Two entities that might be the same one. Merging joins them; keeping them separate is remembered for good.'},
  {kind:'consolidation',label:'Duplicate memories',
   ask:'Memories that say the same thing. Merging replaces them with the text shown; the originals stay under Archive.'},
  {kind:'role',label:'Roles',
   ask:'Words for a role someone holds, such as landlord or customers, that were filed as if they were things. Ticked names are removed, the rest are kept and not asked about again. The memories keep saying who holds the role, and a removed name can be restored under Archive.'},
  {kind:'entity_review',label:'Not an entity?',
   ask:'Names the model judged not to be a person, place or thing. Ticked names are removed, the rest are kept and not asked about again. Removing a name never touches the memories behind it.'},
];
let lastQueue=[],queueTab=null;
async function loadUpkeep(){
  const info=await api('/api/v1/maintenance');
  lastQueue=info.queue||[];
  renderUpkeepQueue(lastQueue);
  renderUpkeepPasses(info);
}
function upkeepCount(n){
  document.getElementById('ktab-maintenance').textContent=n?`Upkeep · ${n}`:'Upkeep';
  const badge=document.getElementById('upkeepbadge');
  badge.hidden=!n;badge.textContent=n>99?'99+':String(n);
  badge.title=n?`${n} thing${n===1?'':'s'} waiting for a yes or a no`:'';
}
async function loadUpkeepBadge(){
  try{upkeepCount((await api('/api/v1/maintenance/count')).count||0)}catch(error){}
}
function showQueueTab(kind){queueTab=kind;renderUpkeepQueue(lastQueue)}
function renderUpkeepQueue(queue){
  const el=document.getElementById('upkeepqueue');
  upkeepCount(queue.length);
  if(!queue.length){el.innerHTML='<div class="empty">Nothing needs your attention right now.</div>';return}
  const byKind={};
  for(const item of queue)(byKind[item.kind]??=[]).push(item);
  const sections=QUEUE_SECTIONS.filter(sec=>byKind[sec.kind]);
  if(!sections.some(sec=>sec.kind===queueTab))queueTab=sections[0].kind;
  const tabs=sections.map(sec=>`<button aria-pressed="${sec.kind===queueTab}" onclick='showQueueTab(${JSON.stringify(sec.kind)})'>${esc(sec.label)} <span class="cnt">${byKind[sec.kind].length}</span></button>`).join('');
  const section=sections.find(sec=>sec.kind===queueTab),items=byKind[section.kind];
  const listed=(section.kind==='entity_review'||section.kind==='role')&&items.length>5;
  const body=listed?queueChecklist(section,items):items.map(queueRow).join('');
  el.innerHTML=`<div class="knowledge-tabs queue-tabs">${tabs}</div>
    <p class="hint">${esc(section.ask)}</p><div class="queue-body">${body}</div>`;
  const card=el.querySelector('.foldcard');if(card)foldChanged(card);
}
function queueRow(item){
  const replaces=item.replaces&&item.replaces.length
    ?`<details class="qdetail"${item.replaces_label?' open':''}><summary>${esc(item.replaces_label||`the ${item.replaces.length} memories it replaces`)}</summary><ul>${item.replaces.map(c=>`<li>${esc(c)}</li>`).join('')}</ul></details>`:'';
  return `<div class="tagrow qrow"><span class="name"><b>${esc(item.title)}</b>
    ${item.detail?`<div class="hint">${esc(item.detail)}</div>`:''}${replaces}</span>
    <button class="q-yes" onclick='decideUpkeep(${JSON.stringify(item.kind)},${JSON.stringify(item.id)},"accept",this)'>${esc(item.accept)}</button>
    <button class="q-no" onclick='decideUpkeep(${JSON.stringify(item.kind)},${JSON.stringify(item.id)},"decline",this)'>${esc(item.decline)}</button>
    ${item.other?`<button class="q-no" onclick='decideUpkeep(${JSON.stringify(item.kind)},${JSON.stringify(item.id)},"other",this)'>${esc(item.other)}</button>`:''}</div>`;
}
function queueChecklist(section,items){
  const sorted=[...items].sort((a,b)=>a.title.localeCompare(b.title,undefined,{sensitivity:'base'}));
  const first=items[0];
  return `<div class="foldcard" data-fold="${esc(section.kind)}" data-accept="${esc(first.accept)}" data-decline="${esc(first.decline)}">
    <div class="foldbar">
      <input type="search" placeholder="filter ${items.length} names..." oninput="filterFold(this)" title="show only names containing this">
      <button class="act" onclick="tickFold(this,true)">tick all shown</button>
      <button class="act" onclick="tickFold(this,false)">untick all shown</button>
      <span class="cnt foldcount"></span>
    </div>
    <div class="fold" onchange="foldChanged(this)">${sorted.map(item=>`<label class="foldpick-row" title="${esc(item.title)}"><input type="checkbox" class="foldpick" value="${esc(item.id)}" checked><span>${esc(item.title)}</span></label>`).join('')}</div>
    <div class="foldbar foldapply"><button class="q-yes" onclick='decideFolded(${JSON.stringify(section.kind)},this)'></button></div></div>`;
}
function foldChanged(el){
  const card=el.closest('.foldcard'),picks=[...card.querySelectorAll('.foldpick')];
  const n=picks.filter(c=>c.checked).length,rest=picks.length-n;
  card.querySelector('.foldcount').textContent=`${n} of ${picks.length} ticked`;
  const button=card.querySelector('.foldapply button');
  button.textContent=n?`${card.dataset.accept} ${n}`+(rest?`, ${card.dataset.decline} ${rest}`:'')
    :`${card.dataset.decline} all ${picks.length}`;
}
function tickFold(button,on){
  const card=button.closest('.foldcard');
  card.querySelectorAll('.foldpick-row').forEach(row=>{if(!row.hidden)row.querySelector('.foldpick').checked=on});
  foldChanged(card);
}
function filterFold(input){
  const q=input.value.trim().toLowerCase();
  input.closest('.foldcard').querySelectorAll('.foldpick-row').forEach(row=>{
    row.hidden=!!q&&!row.textContent.toLowerCase().includes(q);
  });
}
async function decideUpkeep(kind,id,decision,button){
  const row=button.closest('.tagrow');
  row.querySelectorAll('button').forEach(b=>b.disabled=true);
  try{
    await api('/api/v1/maintenance/decide',{method:'POST',body:JSON.stringify({kind,id,decision})});
  }catch(error){
    alert('That could not be applied; it may have changed meanwhile. The list has been refreshed.');
    await loadUpkeep();return;
  }
  lastQueue=lastQueue.filter(item=>!(item.kind===kind&&item.id===id));
  renderUpkeepQueue(lastQueue);
  // merges and removals show up elsewhere without a reload
  await Promise.all([loadEntities(),loadSearchFilters(),loadStats(),loadMapData()]);
  if(kind==='conflict')loadAll();
}
async function decideFolded(kind,button){
  const card=button.closest('.foldcard');
  const picks=[...card.querySelectorAll('.foldpick')];
  const accept=picks.filter(c=>c.checked).map(c=>c.value);
  const decline=picks.filter(c=>!c.checked).map(c=>c.value);
  button.disabled=true;button.textContent='applying...';
  try{
    if(accept.length)await api('/api/v1/maintenance/decide',{method:'POST',body:JSON.stringify({kind,ids:accept,decision:'accept'})});
    if(decline.length)await api('/api/v1/maintenance/decide',{method:'POST',body:JSON.stringify({kind,ids:decline,decision:'decline'})});
  }catch(error){
    alert('Some of those could not be applied. The list has been refreshed.');
  }
  await Promise.all([loadUpkeep(),loadEntities(),loadSearchFilters(),loadStats(),loadMapData()]);
}
function renderUpkeepPasses(info){
  const el=document.getElementById('upkeeplist');
  const missing=p=>(p.needs_llm&&!info.llm_available) ? 'a language model'
    : (p.needs_decider&&!info.decider_available) ? 'a decision provider' : '';
  el.innerHTML=info.passes.map(p=>{
    const need=missing(p);
    const state=need?`<span class="cnt">needs ${need}</span>`
      :info.paused?'<span class="cnt">paused</span>'
      :p.automatic?'<span class="syn">on</span>'
      :'<span class="cnt">off</span>';
    const every=p.automatic&&p.interval_days?` Every ${p.interval_days} days.`:'';
    const last=p.last?` Last run ${esc(whenText(p.last.at))}: ${esc(describePass(p.last.result))}.`
      :(p.last_run?` Last run ${esc(whenText(p.last_run))}.`:' Has not run yet.');
    const toggle=p.toggleable&&!need
      ? `<button class="act" onclick='togglePass(${JSON.stringify(p.key)},${!p.automatic})'
           title="${p.automatic?'stop running this on its own':'run this on its own from now on'}">${p.automatic?'turn off':'turn on'}</button>`
      : '';
    const run=p.run_url&&!need
      ? `<button class="act" onclick='runPass(${JSON.stringify(p.run_url)},this,${JSON.stringify(p.key)})'
           title="run this pass right now">run now</button>`
      : '';
    return `<div class="tagrow" id="pass-${esc(p.key)}"><span class="name"><b>${esc(p.label)}</b> ${state}
      <div class="hint">${esc(p.detail)}${every}${last}</div>
      <div class="hint passlog" id="passlog-${esc(p.key)}"></div></span>${run}${toggle}</div>`;
  }).join('')+backfillRow(info);
  const who=info.decider_available
    ? `Typed questions go to <b>${esc(info.decider)}</b>.`
    : 'No decision provider is configured, so the passes that need one are off.';
  const gate=info.merge_gate>1
    ? ' Entities never merge on an answer from a model here, because no calibrated decision provider answers: two of one name are joined by rule, and every other proposed merge is queued above.'
    : ` Entities merge on their own above ${esc(String(info.merge_gate))} confidence; anything less sure is queued above.`;
  document.getElementById('upkeepwho').innerHTML=`<div class="hint">${who}${gate} Every run is written to the server log too.</div>`;
  const pause=document.getElementById('upkeeppause');
  pause.textContent=info.paused?'Resume automatic upkeep':'Pause automatic upkeep';
  pause.setAttribute('aria-pressed',String(!!info.paused));
  const on=info.passes.filter(p=>p.automatic&&!missing(p)).length;
  document.getElementById('upkeepsummary').textContent=info.paused?'paused':`${on} of ${info.passes.length} passes on`;
}
// Backfill types is listed with the passes but never runs on its own: it is
// for people and things saved before entities had a type.
const BACKFILL_TITLE='Ask the language model for the type of every person or thing that has none yet.';
function backfillRow(info){
  const need=!info.llm_available;
  return `<div class="tagrow" id="pass-backfill-types"><span class="name"><b>Backfill types</b> <span class="cnt">${need?'needs a language model':'by hand'}</span>
      <div class="hint">${BACKFILL_TITLE} Only runs when asked.</div>
      <div class="hint passlog" id="passlog-backfill-types"></div></span>${need?'':`<button class="act" onclick="backfillTypes(this)" title="${BACKFILL_TITLE}">run now</button>`}</div>`;
}
async function togglePause(){
  const paused=document.getElementById('upkeeppause').getAttribute('aria-pressed')!=='true';
  await api('/api/v1/maintenance/pause',{method:'POST',body:JSON.stringify({paused})});
  await loadUpkeep();
}
async function togglePass(key,enabled){
  await api('/api/v1/maintenance/toggle',{method:'POST',
    body:JSON.stringify({key,enabled})});
  await loadUpkeep();
}
async function runPass(url,button,key){
  const original=button.textContent;
  button.disabled=true;button.textContent='running...';
  let result=null,failed=null;
  try{ result=await api(url,{method:'POST',body:'{}'}); }
  catch(err){ failed=String(err&&err.message||err); }
  finally{ button.disabled=false;button.textContent=original; }
  const when=new Date().toLocaleTimeString();
  const line=failed?`${when} - failed: ${failed}`:`${when} - ${describePass(result)}`;
  await Promise.all([loadUpkeep(),loadEntities(),loadSearchFilters(),loadStats(),loadMapData()]);
  const after=document.getElementById('passlog-'+key);
  if(after){ after.textContent=line; after.classList.add(failed?'err':'ran'); }
}
// -- tags: deleted on every memory filed under them
async function tagOp(body){
  await api('/api/v1/tags/edit',{method:'POST',body:JSON.stringify(body)});
  activeMapKey=null;clearMapEntityDetail();
  await Promise.all([loadEntities(),loadSearchFilters(),loadMapData()]);
  await search();
}
async function deleteTagEntity(id){
  const tag=tagNames[id];
  if(!tag||!confirm('Delete tag "'+tag+'" from all memories? The memories stay.'))return;
  await tagOp({op:'delete',tag});
  if(document.getElementById('entitydetail').dataset.entityId===id)closeEntity();
}

// -- the Entities tab: people, things and tags in one list ------------------
// A tag is an entity of the type "topic", shown as "tag". The list is drawn
// again from what was loaded, so a type chip or the name filter costs no
// request. A type can hold hundreds of names, so each is capped until asked.
const ENTITY_ROW_CAP=12,ENTITY_TYPE_CAP=200;
// The name the owner's entity carries until their own name is known
// (OWNER_PLACEHOLDER in intelligence/extraction.py).
const OWNER_PLACEHOLDER='the user';
const DELETE_TAG_TITLE='Take this tag off every memory filed under it. The memories stay.';
const HUB_TITLE='Hide the people and things that are not hubs. A name is a hub when the name screen called it a named thing, or it is a person, organization, project, product or place, or, without a verdict from the screen, two memories mention it. A name the screen called a value or a role is not. Tags stay listed.';
function renameTitle(tag){
  return tag?'Rename this tag on every memory filed under it.':'Change the name. The old name stays as an alias.';
}
let entityRows=[],entityRelations=0,entityType='all',entitySelected=new Set(),
  entityExpanded=new Set(),hubsOnly=false;
// Tag names by entity id: a tag is deleted, and filtered on, by its name.
const tagNames={};
function tagKey(entity){return String(entity.normalized||entity.name||'').trim().toLowerCase()}
function rememberTag(entity){if(entity&&entity.entity_type===TAG_TYPE)tagNames[entity.id]=tagKey(entity)}
async function loadEntities(){
  // Merge proposals are not listed here: Upkeep asks about them, under Needs you.
  const [entities,relations]=await Promise.all([
    api('/api/v1/entities?limit=100000&include_merged=true&kind=any'),
    api('/api/v1/relations?limit=2000')]);
  knowledgeNames={};
  entities.forEach(entity=>{knowledgeNames[entity.id]=entity.name;rememberTag(entity)});
  entityRows=entities.filter(entity=>!entity.merged_into);
  entityRelations=relations.length;
  const live=new Set(entityRows.map(entity=>entity.id));
  entitySelected=new Set([...entitySelected].filter(id=>live.has(id)));
  renderEntityList();
}
// What the tab shows of ``rows``: those whose name holds ``needle`` and, with
// ``hubs``, only the people and things that are hubs (a tag is never one, and
// stays). One chip per type counts them; the groups hold the rows of the type
// picked, or of every type, each capped until it is expanded.
function entityListView(rows,{type='all',needle='',hubs=false,expanded=new Set()}={}){
  const q=String(needle).trim().toLowerCase();
  const shown=rows.filter(entity=>!entity.merged_into
    &&(!hubs||entity.hub||entity.entity_type===TAG_TYPE)
    &&(!q||String(entity.name).toLowerCase().includes(q)));
  const byType={};
  shown.forEach(entity=>(byType[entity.entity_type||'untyped']??=[]).push(entity));
  const order=Object.keys(byType).sort((a,b)=>typeLabel(a).localeCompare(typeLabel(b)));
  const chips=[{type:'all',label:'all',count:shown.length},
    ...order.map(key=>({type:key,label:typeLabel(key),count:byType[key].length}))];
  if(type!=='all'&&!byType[type])chips.push({type,label:typeLabel(type),count:0});
  const cap=type==='all'?ENTITY_ROW_CAP:ENTITY_TYPE_CAP;
  const groups=(type==='all'?order:[type]).map(key=>{
    const all=(byType[key]||[]).slice().sort((a,b)=>a.name.localeCompare(b.name));
    const listed=expanded.has(key)?all:all.slice(0,cap);
    return {type:key,label:typeLabel(key),rows:listed,total:all.length,hidden:all.length-listed.length,cap};
  });
  return {chips,groups,total:shown.length};
}
function entityRow(entity){
  const tag=entity.entity_type===TAG_TYPE,id=entity.id,count=entity.memories||0;
  return `<div class="tagrow">
    <input type="checkbox" value="${esc(id)}"${entitySelected.has(id)?' checked':''} onchange='pickEntity(${jsArg(id)},this.checked)' title="Check to combine it with the other checked entries.">
    <span class="name"><button class="entity-link" onclick='openEntity(${jsArg(id)})' title="Open it: what is known, its memories, and what you can change.">${entity.home?`<span class="cnt">${esc(entity.home.name)} / </span>`:''}${esc(entity.name)}</button>
      <span class="cnt" title="${count} memor${count===1?'y':'ies'}">${count}</span></span>
    <button class="act" onclick='renameEntity(${jsArg(id)})' title="${renameTitle(tag)}">rename</button>
    ${tag?`<button class="act del" onclick='deleteTagEntity(${jsArg(id)})' title="${DELETE_TAG_TITLE}">delete</button>`:''}
  </div>`;
}
function renderEntityList(){
  const needle=document.getElementById('entsearch')?.value||'';
  const view=entityListView(entityRows,{type:entityType,needle,hubs:hubsOnly,expanded:entityExpanded});
  document.getElementById('enttypes').innerHTML=view.chips.map(chip=>
    `<button aria-pressed="${chip.type===entityType}" onclick='setEntityType(${jsArg(chip.type)})' title="${chip.type==='all'?'Show every type.':'Show only the entries of this type.'}">${esc(chip.label)}<span class="cnt">${chip.count}</span></button>`).join('');
  const all=entityRows.length;
  document.getElementById('entcount').innerHTML=esc((view.total===all?all+' names':view.total+' of '+all+' names')
    +', '+entityRelations+' relations')
    +` <button class="act" onclick="toggleHubsOnly()" aria-pressed="${hubsOnly}" title="${hubsOnly?'List every name again.':HUB_TITLE}">${hubsOnly?'every name':'hubs only'}</button>`;
  updateEntitySel();
  const el=document.getElementById('entlist');
  if(!all){el.innerHTML='<div class="empty">No entities yet.</div>';return}
  if(!view.groups.some(group=>group.total)){
    el.innerHTML=`<div class="empty">${needle.trim()?`No name matches "${esc(needle.trim())}".`:'Nothing of this type.'}</div>`;return;
  }
  el.innerHTML=view.groups.filter(group=>group.total).map(group=>{
    let more='';
    if(group.hidden>0)more=`<div class="tagrow"><button class="act" onclick='toggleEntityType(${jsArg(group.type)})'>show ${group.hidden} more</button></div>`;
    else if(entityExpanded.has(group.type)&&group.total>group.cap)more=`<div class="tagrow"><button class="act" onclick='toggleEntityType(${jsArg(group.type)})'>show less</button></div>`;
    return `<div class="ent-group"><span>${esc(group.label)}</span><span class="cnt">${group.total}</span></div>`
      +group.rows.map(entityRow).join('')+more;
  }).join('');
}
function setEntityType(type){entityType=type;renderEntityList()}
function toggleEntityType(type){
  entityExpanded.has(type)?entityExpanded.delete(type):entityExpanded.add(type);
  renderEntityList();
}
function toggleHubsOnly(){hubsOnly=!hubsOnly;renderEntityList()}
// The combine panel offers what was checked when it opened, so a change closes it.
function pickEntity(id,on){on?entitySelected.add(id):entitySelected.delete(id);closeCombine();updateEntitySel()}
// Combine takes two or more, so its button shows only from the second check.
function updateEntitySel(){
  const n=entitySelected.size;
  document.getElementById('entsel').textContent=n?`${n} selected`:'none selected';
  document.getElementById('entcombinebtn').hidden=n<2;
}
// One is kept and the rest go into it (``/entities/merge``), tags too. The
// store always files a tag combined with a person or thing under that one, so
// with one among the checked only a person or thing is offered to keep.
// The first option is the one picked to keep: a real name before the owner's
// placeholder name, then the one with the most memories. The placeholder stays
// on offer, last, for when it is kept on purpose.
function combineKeepOptions(picked){
  const things=picked.filter(entity=>entity.entity_type!==TAG_TYPE);
  const placeholder=entity=>String(entity.name||'').trim().toLowerCase()===OWNER_PLACEHOLDER?1:0;
  return (things.length?things:picked).slice()
    .sort((a,b)=>placeholder(a)-placeholder(b)||(b.memories||0)-(a.memories||0));
}
async function combineSelected(){
  const picked=entityRows.filter(entity=>entitySelected.has(entity.id));
  if(picked.length<2){alert('Check at least two to combine.');return}
  const memories=n=>`${n} memor${n===1?'y':'ies'}`;
  const box=document.getElementById('entcombine');
  box.innerHTML=`<div class="hint" style="margin:0">Combine ${picked.length} into one. Pick the one to keep: the others go into it with their memories. With a person or thing checked, a tag goes into it. To give the result a new name, rename it afterwards. Archive, Merged names can undo a merge into a person or thing; two tags combined stay one.</div>
    <div class="entity-duplicate"><select id="entcombinekeep" title="The one that stays. The others go into it.">${combineKeepOptions(picked).map(entity=>`<option value="${esc(entity.id)}">${esc(entity.name)} · ${esc(typeLabel(entity.entity_type))} · ${memories(entity.memories||0)}</option>`).join('')}</select>
      <button class="primary" onclick="applyCombine()" title="Combine the checked entries into the one picked here.">Combine</button>
      <button onclick="closeCombine()" title="Close this and change nothing.">Cancel</button></div>`;
  box.hidden=false;
}
function closeCombine(){const box=document.getElementById('entcombine');box.hidden=true;box.innerHTML=''}
async function applyCombine(){
  const keepId=document.getElementById('entcombinekeep').value;
  const picked=entityRows.filter(entity=>entitySelected.has(entity.id));
  const keep=picked.find(entity=>entity.id===keepId);if(!keep)return;
  const others=picked.filter(entity=>entity.id!==keepId);
  if(!confirm(`Combine ${others.map(entity=>entity.name).join(', ')} into ${keep.name}? Memories and names are kept.`))return;
  const refused=[];
  for(const other of others){
    const result=await api('/api/v1/entities/merge',{method:'POST',body:JSON.stringify({keep_id:keepId,merge_id:other.id})});
    if(result.error)refused.push(other.name+': '+result.error);
  }
  if(refused.length)alert('Not combined: '+refused.join('; '));
  closeCombine();entitySelected.clear();updateEntitySel();
  await Promise.all([loadEntities(),loadStats(),loadMapData(),loadSearchFilters()]);
  await search();
  await openEntity(keepId);
}
// Where this entity belongs and what belongs to it. Both are worked out from
// the memories, so there is nothing here to file by hand.
function placeBlock(detail){
  const lines=[];
  if(detail.home)lines.push(`Part of <button class="entity-link" onclick='openEntity(${JSON.stringify(detail.home.id)})'>${esc(detail.home.name)}</button>`
    +` <span class="cnt">${detail.home.source==='relation'?'stated in a memory':detail.home.source==='judged'?'a version or a part of it, at '+Math.round(detail.home.share*100)+'%':'appears with it in '+Math.round(detail.home.share*100)+'% of its memories'}</span>`);
  if(detail.parts&&detail.parts.length)lines.push(`${detail.parts.length} part${detail.parts.length===1?'':'s'}: `
    +detail.parts.slice(0,40).map(part=>`<button class="entity-link" onclick='openEntity(${JSON.stringify(part.id)})'>${esc(part.name)}</button>`).join(', ')
    +(detail.parts.length>40?` <span class="cnt">and ${detail.parts.length-40} more</span>`:''));
  if(detail.entity&&detail.entity.entity_type==='topic')lines.push('<span class="cnt">A tag: the memories below are filed under it.</span>');
  else if(!detail.hub)lines.push('<span class="cnt">Not on the map: so far this is a phrase on its memories. That changes when the evidence does.</span>');
  return lines.length?`<div class="hint">${lines.join('<br>')}</div>`:'';
}
function entityIdentityBlock(entity,aliases){
  return `${entity.description?`<div class="description">${esc(entity.description)}</div>`:''}
    <div class="alias-list">${aliases.map(alias=>`<span>${esc(alias)}</span>`).join('')||'<span>No aliases yet.</span>'}</div>`;
}
function knowledgeEntityHeadHtml(id,entity,aliases,memories){
  const arg=JSON.stringify(id),tag=entity.entity_type===TAG_TYPE;
  return `<h3><button class="x" style="float:right;border:none;background:none;color:var(--dim);cursor:pointer" title="close" onclick="closeEntity()">x</button><span id="knowledgeentityname">${esc(entity.name)}</span> ${entityTypeBadge('knowledge',entity.entity_type)}</h3>
    <div id="knowledgeentityidentity">${aliases?entityIdentityBlock(entity,aliases):DESCRIPTION_LOADING}</div>
    <div class="entity-actions">
      <button class="act" onclick='openEntityTimeline("knowledge",${arg})' title="Every memory about this, in time order.">timeline</button>
      <button class="act" onclick='renameEntity(${arg})' title="${renameTitle(tag)}">rename</button>
      ${tag?'':`<button class="act" onclick="togglePicker(this,'knowledgetypepicker')" title="Change what this entity is: a person, an organization, a concept and so on.">change type...</button>
      <button class="act" onclick='addAlias(${arg})' title="Add another name for this entity.">add alias</button>`}
      <button class="act" onclick='toggleKnowledgeDuplicatePicker(this,${arg})' title="Say this is the same as another entity, and combine the two.">is duplicate of...</button>
      ${tag?`<button class="act danger" onclick='deleteTagEntity(${arg})' title="${DELETE_TAG_TITLE}">delete tag</button>`
        :`<button class="act danger" onclick='removeEntity(${arg},Number(document.getElementById("entitydetail").dataset.memories)||0)' title="Remove this name. If more than one memory mentions it, it is kept as a tag on them.">not an entity</button>`}
    </div>
    ${tag?'':entityTypePicker('knowledge',id,entity.entity_type)}
    <div class="entity-duplicate" id="knowledgeduplicatepicker" data-memories="${memories}" hidden>
      <select id="knowledgeduplicatetarget" onchange="document.getElementById('knowledgeduplicatebtn').disabled=!this.value" title="Choose the entity this is a duplicate of.">
        <option value="">pick the one it duplicates...</option>
      </select>
      <button id="knowledgeduplicatebtn" disabled onclick='mergeKnowledgeEntity(${arg})' title="Combine this entity into the selected entity; memories are preserved.">Combine</button>
    </div>`;
}
async function openEntity(id){
  setKnowledgeOpen(true);showKnowledge('entities');
  const box=document.getElementById('entitydetail');box.dataset.entityId=id;
  // the name and the buttons first: the answer may wait on a new description
  const known=knownEntity(id);
  box.dataset.memories=known?known.memories:0;
  box.innerHTML=known
    ?`<div class="detail">${knowledgeEntityHeadHtml(id,known,null,known.memories)}<div id="knowledgeentitybody"><div class="hint">loading memories...</div></div></div>`
    :'<div class="hint">loading entity...</div>';
  const detail=await api('/api/v1/entities/'+encodeURIComponent(id));
  // Clicking one entity and then another before the first had loaded let the
  // slower reply win, so the panel showed the one you had moved away from.
  if(box.dataset.entityId!==id)return;
  const entity=detail.entity,aliases=detail.aliases||[],tag=entity.entity_type===TAG_TYPE;
  if(tag)rememberTag(entity);
  const memories=Math.max(known?known.memories:0,detail.memories.length);
  box.dataset.memories=memories;
  const body=`${placeBlock(detail)}
    ${relationsBlock(id,detail)}
    <div class="hint">${detail.memories.length} active supporting memor${detail.memories.length===1?'y':'ies'}</div>
    ${detail.memories.map(memory=>`<div class="tagrow"><span class="name">${esc(memory.content)}</span><button class="act" onclick='showMemory(${JSON.stringify(memory.id)})'>open</button></div>`).join('')||'<div class="empty">No active supporting memories.</div>'}`;
  if(!known||(known.entity_type===TAG_TYPE)!==tag){
    box.innerHTML=`<div class="detail">${knowledgeEntityHeadHtml(id,entity,aliases,memories)}<div id="knowledgeentitybody">${body}</div></div>`;
    return;
  }
  document.getElementById('knowledgeentityname').textContent=entity.name;
  showEntityType('knowledge',entity.entity_type);
  document.getElementById('knowledgeentityidentity').innerHTML=entityIdentityBlock(entity,aliases);
  document.getElementById('knowledgeduplicatepicker').dataset.memories=memories;
  document.getElementById('knowledgeentitybody').innerHTML=body;
}
// Relations read as "this entity -> predicate -> that one", so they belong next
// to the entity they describe. A flat list of every edge in the store had no
// subject to be about. These are also the edges relational search traverses, so
// this doubles as the explanation for why a search reached a given memory.
function relationsBlock(id,detail){
  const rels=detail.relations||[],names=detail.relation_names||{};
  if(!rels.length)return '<div class="hint">No relations recorded yet.</div>';
  const name=eid=>esc(names[eid]||'?');
  const rows=rels.map(r=>{
    const outgoing=r.subject===id;
    const other=outgoing?r.object:r.subject;
    return `<div class="tagrow"><span class="name">
      <span class="cnt">${outgoing?'':'&larr; '}${esc(r.predicate)}${outgoing?' &rarr;':''}</span>
      <button class="entity-link" onclick='openEntity(${JSON.stringify(other)})'>${name(other)}</button>
      </span>${r.memory_id?`<button class="act" onclick='showMemory(${JSON.stringify(r.memory_id)})'>evidence</button>`:''}</div>`;
  }).join('');
  return `<div class="hint">${rels.length} relation${rels.length===1?'':'s'}</div>${rows}`;
}
function closeEntity(){const box=document.getElementById('entitydetail');box.innerHTML='';delete box.dataset.entityId}
// Every other name on the entities page, so the one this duplicates can be
// picked. A duplicate usually has the same name as the one it duplicates, so
// each row also says its type and how many memories mention it: that is what
// tells two "Jonas" apart. The busier of two same-named rows comes first.
function knowledgeEntityTargetOptions(entities,entityId){
  return entities
    .filter(entity=>entity.id!==entityId&&!entity.merged_into)
    .sort((a,b)=>a.name.localeCompare(b.name)||(b.memories||0)-(a.memories||0))
    .map(entity=>{
      const count=entity.memories||0;
      return `<option value="${esc(entity.id)}" data-name="${esc(entity.name)}" data-memories="${count}">${esc(entity.name)} · ${esc(typeLabel(entity.entity_type))} · ${count} memor${count===1?'y':'ies'}</option>`;
    })
    .join('');
}
// The list is only fetched the first time the button is pressed for this entity.
async function toggleKnowledgeDuplicatePicker(button,entityId){
  const select=document.getElementById('knowledgeduplicatetarget');
  if(!select.dataset.loaded){
    select.dataset.loaded='1';
    try{
      const entities=await api('/api/v1/entities?limit=100000&kind=any');
      select.insertAdjacentHTML('beforeend',knowledgeEntityTargetOptions(entities,entityId));
    }catch(error){delete select.dataset.loaded;alert('Could not load the list of entities.');return}
  }
  toggleDuplicatePicker(button,'knowledge');
}
// This entity is folded into the chosen one, which then opens, so what the
// two became is on screen straight away: its memories and its aliases now
// include this one's.
async function mergeKnowledgeEntity(entityId){
  const select=document.getElementById('knowledgeduplicatetarget');
  const targetId=select.value;if(!targetId)return;
  const name=document.getElementById('knowledgeentityname').textContent;
  const target=select.selectedOptions[0].dataset;
  // Two same-named records are the usual case, so each side says how many
  // memories it has: "Combine Jonas into Jonas?" does not say which is which.
  const memories=n=>`${n} memor${Number(n)===1?'y':'ies'}`;
  const own=document.getElementById('knowledgeduplicatepicker').dataset.memories;
  if(!confirm(`Combine ${name} (${memories(own)}) into ${target.name} (${memories(target.memories)})? Memories and aliases will be preserved.`))return;
  const result=await api('/api/v1/entities/merge',{method:'POST',body:JSON.stringify({keep_id:targetId,merge_id:entityId})});
  if(result.error){alert(result.error);return}
  await Promise.all([loadEntities(),loadStats(),loadMapData(),loadSearchFilters()]);
  await openEntity(result.kept_id||targetId);
}
// A button rather than a field, so rename, add alias and not an entity read as
// the three things you can do to a name. Rename asks the same way.
async function addAlias(id){
  const alias=(prompt('Another name for "'+(knowledgeNames[id]||'this entity')+'":')||'').trim();
  if(!alias)return;
  const result=await api('/api/v1/entities/'+encodeURIComponent(id)+'/aliases',{method:'POST',body:JSON.stringify({alias})});
  if(result.error){alert(result.error);return}
  syncEntityIdentity(id,result);
  await loadEntities();
}
// "Not an entity" from the list, where the map's copy of the counts is not
// loaded; the name and its supporting memories come from the open panel. The
// name is read off the page: passed through the single-quoted onclick, a name
// like O'Brien ended the attribute early and the button did nothing.
async function removeEntity(id,memories){
  const name=document.getElementById('knowledgeentityname').textContent;
  if(!await confirmNotAnEntity(id,name,memories))return;
  closeEntity();
  await Promise.all([loadEntities(),loadStats(),loadMapData()]);
}
async function confirmNotAnEntity(entityId,name,memories){
  const fallback=memories>1
    ?` Its name will be kept as a tag on ${memories} memories.`
    :' Its memories will stay untouched.';
  if(!confirm(`Mark ${name} as not an entity?${fallback}`))return false;
  const result=await api('/api/v1/entities/remove',
    {method:'POST',body:JSON.stringify({ids:[entityId],preserve_as_tag:true})});
  if(result.error){alert(result.error);return false}
  return true;
}
async function showMemory(id){
  const memory=await api('/api/v1/memories/'+encodeURIComponent(id));
  closeKnowledge();activeMapKey=null;clearMapEntityDetail();haveMore=false;render([memory]);
}
async function backfillTypes(button){
  const original=button.textContent;
  button.disabled=true;button.textContent='running...';
  let result=null,failed=null;
  try{ result=await api('/api/v1/entities/backfill-types',{method:'POST',body:'{}'}); }
  catch(err){ failed=String(err&&err.message||err); }
  finally{ button.disabled=false;button.textContent=original; }
  const when=new Date().toLocaleTimeString();
  const said=failed?`failed: ${failed}`
    :typeof result.skipped==='string'?`not run: ${result.skipped}`:describePass(result);
  await Promise.all([loadEntities(),loadMapData()]);
  const log=document.getElementById('passlog-backfill-types');
  if(log){ log.textContent=`${when} - ${said}`; log.classList.add(failed?'err':'ran'); }
}
async function add(infer){
  const t=document.getElementById('newmem').value.trim(); if(!t)return;
  const cs=document.getElementById('newcats').value.split(',').map(s=>s.trim()).filter(Boolean);
  // Clear the form first: the text is durably stored before the response comes
  // back, so making the user watch extraction finish buys them nothing.
  document.getElementById('newmem').value=''; document.getElementById('newcats').value='';
  const res=await api('/api/v1/memories',{method:'POST',
    body:JSON.stringify({content:t,infer,defer:infer,categories:cs.length?cs:undefined})});
  if(res.warnings&&res.warnings.length)alert(res.warnings.join('\\n'));
  loadAll(); loadStats(); loadMapData();
}
async function distill(id){
  const r=await fetch('/api/v1/memories/'+id+'/distill',{method:'POST',headers:H});
  const data=await r.json().catch(()=>null);
  if(!r.ok){alert((data&&data.error)||('Distillation failed ('+r.status+').'));return}
  if(data.warnings&&data.warnings.length)alert(data.warnings.join('\\n'));
  loadAll(); loadStats(); loadMapData();
}
async function del(id){await api('/api/v1/memories/'+id,{method:'DELETE'}); loadAll(); loadStats(); loadMapData();}
function startEdit(id){editingId=id;render(current)}
function cancelEdit(){editingId=null;render(current)}
async function saveEdit(id){
  const content=document.getElementById('edit-note').value.trim(); if(!content)return;
  const cats=document.getElementById('edit-cats').value.split(',').map(s=>s.trim()).filter(Boolean);
  // Editing text re-runs entity analysis, which is several provider calls. Show
  // the saved row at once and let that finish behind it; if it fails, say so and
  // put the editor back rather than pretending the edit landed.
  const before=current.find(m=>m.id===id);
  editingId=null;
  current=current.map(m=>m.id===id?{...m,content,categories:cats,saving:true}:m);
  render(current);
  try{
    const updated=await api('/api/v1/memories/'+id,{method:'PATCH',
      body:JSON.stringify({content,categories:cats})});
    if(updated.error)throw new Error(updated.error);
    current=current.map(m=>m.id===id?{...m,...updated,saving:false}:m);
  }catch(error){
    alert('Could not save that edit: '+error.message);
    current=current.map(m=>m.id===id?before:m);
    editingId=id;
  }
  render(current);
  await loadMapData();
}
async function exportMemories(){
  const backup=await api('/api/v1/export');
  if(backup.error){alert(backup.error);return}
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(backup,null,2)+'\\n'],{type:'application/json'}));
  a.download='memry-backup-'+new Date().toISOString().slice(0,10)+'.json';
  a.click(); URL.revokeObjectURL(a.href);
}
async function importMemories(file){
  if(!file)return;
  const text=((await file.text())||'').trim(); if(!text)return;
  let payload;
  try{payload=JSON.parse(text)}
  catch{
    try{payload=text.split('\\n').map(line=>line.trim()).filter(Boolean).map(line=>JSON.parse(line))}
    catch{alert('Not a valid Memry JSON or JSONL file.');return}
  }
  const isBackup=payload&&payload.format==='memry-backup';
  const rows=Array.isArray(payload)?payload:[payload];
  const body=isBackup?payload:{memories:rows};
  const btn=document.getElementById('importbtn');
  btn.textContent='importing…';
  try{
    const res=await api('/api/v1/import',{method:'POST',body:JSON.stringify(body)});
    if(res&&res.error)alert(res.error);
    else if(isBackup)alert('Backup restored: '+res.inserted+' records added, '+res.unchanged+' already identical.');
    else if(res&&res.imported!==undefined){
      const notes=[];
      if(res.deduplicated)notes.push(res.deduplicated+' duplicates skipped');
      if(res.skipped)notes.push(res.skipped+' empty rows skipped');
      alert('Imported '+res.imported+' of '+rows.length+(notes.length?' ('+notes.join(', ')+')':'')+'.');
    }
    else alert('Import failed.');
  }catch{alert('Import failed.')}
  btn.textContent='import';
  loadAll();loadStats();loadSearchFilters();loadMapData();
}
// -- header menu: one button per account, the rest of the links under it ----
function userMenuOpen(){return document.getElementById('usermenu').hidden===false}
function setUserMenu(open){
  document.getElementById('usermenu').hidden=!open;
  document.getElementById('usermenubtn').setAttribute('aria-expanded',open?'true':'false');
}
function toggleUserMenu(){setUserMenu(!userMenuOpen())}
function closeUserMenu(){setUserMenu(false)}
function menuExport(){closeUserMenu();exportMemories()}
function menuAbout(){closeUserMenu();openAbout()}
function chooseImportFile(){closeUserMenu();document.getElementById('importfile').click()}
// Without a signed-in account the sign-out link is hidden and there is no name
// to put on the button, so it says what it is instead.
function initUserMenu(){
  const button=document.getElementById('usermenubtn');
  const links=document.getElementById('accountlinks');
  const name=links&&!links.hidden?(links.dataset.account||'').trim():'';
  button.textContent=name?'@'+name:'menu';
  if(!name&&links)links.hidden=true;
  setUserMenu(false);
}
function labelMemoryTypes(){
  document.querySelectorAll('[data-memory-type]').forEach(node=>{
    const help=MEMORY_TYPE_HELP[node.dataset.memoryType];
    if(help)node.setAttribute('title',help);
  });
}
document.addEventListener('click',event=>{
  if(!userMenuOpen())return;
  if(event.target.closest&&event.target.closest('.menuwrap'))return;
  closeUserMenu();
});
// The type filter hangs over the map, so a click on the map behind it means
// the person is done with it. Its own summary toggles it, hence .gx-types.
function mapEntityFilterOpen(){return document.getElementById('mapEntityFilter').open}
function closeMapEntityFilter(){document.getElementById('mapEntityFilter').open=false}
document.addEventListener('click',event=>{
  const menu=document.getElementById('mapGroupMenu');
  if(menu.open&&!(event.target.closest&&event.target.closest('#mapGroupMenu')))menu.open=false;
});
document.addEventListener('click',event=>{
  if(!mapEntityFilterOpen())return;
  if(event.target.closest&&event.target.closest('.gx-types'))return;
  closeMapEntityFilter();
});

// -- timeline: every memory that carries a time, in order around today ------
const MONTH_NAMES=['January','February','March','April','May','June','July',
  'August','September','October','November','December'];
function timelineMonth(at){
  const parts=String(at).slice(0,7).split('-');
  return (MONTH_NAMES[Number(parts[1])-1]||parts[1])+' '+parts[0];
}
// Where a memory sits: a one-off at its own start, a repeating one at its next
// turn. A yearly date carries no year of its own, so it waits for the next
// occurrence the server worked out; without one there is nothing to place.
function timelinePoint(m){
  const w=m&&m.when;
  if(!w||!w.start)return null;
  const start=String(w.start);
  if(w.recurrence||start.startsWith('--'))
    return m.next_occurrence?String(m.next_occurrence):null;
  return start;
}
// Pure on purpose: rows and a date in, the entries the timeline draws out. The
// ordering and the place of the Today line are the part worth testing, and
// neither needs a DOM.
// With ``said``, a memory that does not say when it happened sits on the day
// it was said, and says so: one entity's timeline is then its whole history.
function timelineEntries(rows,todayISO,said=false){
  const today=String(todayISO||'').slice(0,10);
  const dated=[];
  for(const m of rows||[]){
    const at=timelinePoint(m);
    if(at)dated.push({at:String(at),memory:m});
    else if(said&&m&&m.created_at)dated.push({at:String(m.created_at),memory:m,said:true});
  }
  dated.sort((a,b)=>a.at<b.at?1:(a.at>b.at?-1:0));
  const out=[];
  let month='',todayPlaced=false;
  const openMonth=at=>{
    const label=timelineMonth(at);
    if(label===month)return;
    month=label;out.push({kind:'month',label});
  };
  const placeToday=()=>{
    if(todayPlaced||!today)return;
    todayPlaced=true;openMonth(today);out.push({kind:'today',at:today});
  };
  for(const item of dated){
    if(item.at.slice(0,10)<today)placeToday();
    openMonth(item.at);
    out.push({kind:'row',at:item.at,memory:item.memory,said:!!item.said});
  }
  placeToday();
  return out;
}
// A memory known only to a month or a year ("in April 2025") is stored as the
// whole of it, 2025-04-01 to 2025-04-30. It sits at the start of that period
// but is labelled with it, "April 2025" or "2025", so its first day is not read
// as the day it happened. Any other memory shows its own day and time.
function timelinePrecision(m){
  const w=m&&m.when;
  if(!w||w.recurrence||!w.start||!w.end)return'';
  const start=String(w.start),end=String(w.end),day=/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/;
  if(!day.test(start)||!day.test(end))return'';
  const year=Number(start.slice(0,4)),month=Number(start.slice(5,7));
  const last=new Date(Date.UTC(year,month,0)).getUTCDate();
  if(start.slice(8)==='01'&&end.slice(0,7)===start.slice(0,7)&&Number(end.slice(8))===last)
    return'month';
  if(start.slice(5)==='01-01'&&end===start.slice(0,4)+'-12-31')return'year';
  return'';
}
function timelineLabel(m,at){
  at=String(at);
  const precision=timelinePrecision(m);
  if(precision==='month')return timelineMonth(at);
  if(precision==='year')return at.slice(0,4);
  return at.slice(0,10)+(at.length>10?' '+at.slice(11,16):'');
}
function timelineRepeat(m){
  const w=m.when||{};
  if(!w.recurrence)return'';
  if(w.recurrence==='daily')return'every day';
  return'every '+(WHEN_UNITS[w.recurrence]||w.recurrence);
}
function timelineRow(entry){
  const m=entry.memory;
  const repeat=timelineRepeat(m);
  return `<button class="tl-row" onclick='openTimelineMemory(${JSON.stringify(String(m.id))})'>
    <span class="tl-when"${entry.said?' title="When it happened is not known: this is the day it was said."':''}>${esc(entry.said?'said '+String(entry.at).slice(0,10):timelineLabel(m,entry.at))}</span>
    <span class="tl-text">${esc(m.content)}</span>
    <span class="tl-side">${memoryTypeBadge(m)}${repeat?`<span class="tag when-chip">${esc(repeat)}</span>`:''}</span></button>`;
}
function renderTimeline(rows,entity){
  const el=document.getElementById('timelinebody');
  const entries=timelineEntries(rows,new Date().toISOString().slice(0,10),!!entity);
  if(!entries.some(entry=>entry.kind==='row')){
    el.innerHTML=entity?`<div class="empty">No memories about ${esc(entity.name)} yet.</div>`
      :'<div class="empty">No memories carry a time yet.</div>';return;
  }
  el.innerHTML=entries.map(entry=>
    entry.kind==='month'?`<div class="tl-month">${esc(entry.label)}</div>`
    :entry.kind==='today'?`<div class="tl-today" id="tl-today">Today · ${esc(entry.at)}</div>`
    :timelineRow(entry)).join('');
  // Today near the top: what is coming is above it, what has passed below.
  const marker=document.getElementById('tl-today');
  if(marker)el.scrollTop=Math.max(0,marker.offsetTop-26);
}
function setTimelineOpen(open){
  const modal=document.getElementById('timemodal'),wasOpen=modal.classList.contains('on');
  if(open&&!wasOpen)suspendMapForKnowledge();
  modal.classList.toggle('on',open);
  document.documentElement.classList.toggle('knowledge-open',open);
  document.body.classList.toggle('knowledge-open',open);
  if(!open&&wasOpen)resumeMapAfterKnowledge();
}
const TIMELINE_HINT='Every memory that says when the thing itself happens, newest first. Today opens near the top, with what is still ahead above it.';
// The memories the timeline asks for: those that carry a time, or every
// memory about one entity (a tag by its name, a person or thing by its id).
function timelinePath(entity){
  if(!entity)return '/api/v1/memories?when_since=1900-01-01&limit=1000';
  const tag=entity.entity_type===TAG_TYPE;
  return '/api/v1/memories?limit=1000&'+(tag
    ?'categories='+encodeURIComponent(tagNames[entity.id]||tagKey(entity))
    :'entity_id='+encodeURIComponent(entity.id));
}
// ``entity`` ({id,name,entity_type}) narrows it to one person, thing or tag.
async function openTimeline(entity){
  closeUserMenu();
  document.getElementById('timelinetitle').textContent=entity?'Timeline: '+entity.name:'Timeline';
  document.getElementById('timelinehint').textContent=entity
    ?'Every memory about '+entity.name+', newest first: on the day it happened where a memory says so, else on the day it was said. Today opens near the top.'
    :TIMELINE_HINT;
  setTimelineOpen(true);
  const el=document.getElementById('timelinebody');
  el.innerHTML='<div class="empty">loading…</div>';
  let rows;
  try{rows=await api(timelinePath(entity))}
  catch(error){el.innerHTML='<div class="empty">The timeline could not be loaded.</div>';return}
  renderTimeline(Array.isArray(rows)?rows:[],entity);
}
// The timeline of the entity a panel shows, by its name and type there.
function openEntityTimeline(prefix,entityId){
  const name=document.getElementById(prefix+'entityname')?.textContent||'';
  const known=knownEntity(entityId);
  const type=known?known.entity_type:(entityId in tagNames?TAG_TYPE:null);
  if(prefix==='knowledge')setKnowledgeOpen(false);
  openTimeline({id:entityId,name,entity_type:type});
}
function closeTimeline(){setTimelineOpen(false)}
function openTimelineMemory(id){closeTimeline();showMemory(id)}
window.addEventListener('keydown',event=>{
  if(event.key!=='Escape')return;
  if(userMenuOpen()){closeUserMenu();return}
  if(mapEntityFilterOpen()){closeMapEntityFilter();return}
  if(document.getElementById('timemodal').classList.contains('on'))closeTimeline();
});
let serverInfo={};
async function loadStats(){
  const s=await api('/api/v1/stats');
  serverInfo=s;
  // Only what a person reading their own memory list cares about. The model
  // and backend names live under About, where there is room to say what they
  // mean; here they were just noise, and half of them read "undefined".
  const forgotten=s.forgotten_memories??s.invalidated_memories??0;
  const bits=[`${s.active_memories??'?'} memories`];
  if(forgotten)bits.push(`${forgotten} forgotten`);
  document.getElementById('stats').textContent=bits.join(' · ');
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter')search()});
initUserMenu(); labelMemoryTypes();
syncPanels(); loadStats(); loadSearchFilters(); loadMapData(); loadAll(); loadUpkeepBadge();
</script></body></html>"""


_LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in to Memry</title>
<style>
:root{{--bg:#0b0e14;--panel:#141a24;--line:#232c3b;--text:#dbe4f0;--dim:#8494ab;
--accent:#5eead4;--warn:#f0a35e;font-size:15px}}
@media (prefers-color-scheme: light){{:root{{--bg:#f5f7fa;--panel:#fff;--line:#dde4ee;
--text:#1a2333;--dim:#5c6b82;--accent:#0d9488;--warn:#b45309}}}}
*{{box-sizing:border-box}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);
color:var(--text);font-family:ui-sans-serif,system-ui,Segoe UI,sans-serif}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;
padding:1.8rem;width:min(94vw,26rem)}}
h1{{font-size:1.15rem;margin:.2rem 0 .3rem}}h1 span{{color:var(--accent)}}
p.sub{{color:var(--dim);font-size:.85rem;margin:0 0 1.2rem;line-height:1.45}}
label{{display:block;font-size:.8rem;color:var(--dim);margin:.7rem 0 .25rem}}
input{{width:100%;font:inherit;color:inherit;background:var(--bg);
border:1px solid var(--line);border-radius:8px;padding:.55rem .7rem}}
input:focus{{outline:2px solid var(--accent);outline-offset:-1px}}
.row{{display:flex;gap:.6rem;margin-top:1.3rem}}
button{{flex:1;font:inherit;cursor:pointer;border-radius:8px;padding:.6rem;
border:1px solid var(--line);background:var(--panel);color:inherit}}
button.primary{{background:var(--accent);color:#04211c;border-color:transparent;
font-weight:600}}
.err{{background:color-mix(in srgb,var(--warn) 16%,transparent);border:1px solid var(--warn);
color:var(--warn);border-radius:8px;padding:.5rem .7rem;font-size:.85rem;margin-bottom:1rem}}
.scope{{font-size:.78rem;color:var(--dim);margin-top:1.1rem;border-top:1px solid var(--line);
padding-top:.8rem;line-height:1.5}}
</style></head><body>
<form class="card" method="post" action="/oauth/login">
<h1><span>Mem</span>ry</h1>
<p class="sub"><b>{client}</b> is asking to read and write your memories.</p>
{error}
<input type="hidden" name="request" value="{request_id}">
<label for="account">Account</label>
<input id="account" name="account" autocomplete="username" autofocus required>
<label for="password">Password</label>
<input id="password" name="password" type="password"
       autocomplete="current-password" required>
<div class="row">
  <button type="submit" name="decision" value="deny">Deny</button>
  <button class="primary" type="submit" name="decision" value="approve">Approve</button>
</div>
<p class="scope">Approving lets this client save, search and delete memories in your
namespace only. You can revoke it at any time with
<code>memry account revoke-keys</code> or by disabling the account.</p>
</form></body></html>"""


# Same visual language as the OAuth login, but this one opens a dashboard
# session cookie instead of issuing an authorization code.
_DASH_LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in to Memry</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cpath d='M12,50 L12,30 Q12,20 21,20 Q30,20 30,30 L30,50 M30,30 Q30,20 39,20 Q48,20 48,30 L48,50' fill='none' stroke='%2314b8a6' stroke-width='7' stroke-linecap='round'/%3E%3Ccircle cx='47' cy='10.5' r='4.5' fill='%2314b8a6'/%3E%3Ccircle cx='56' cy='20' r='3.2' fill='%2314b8a6' opacity='.85'/%3E%3Ccircle cx='57.5' cy='30' r='2.2' fill='%2314b8a6' opacity='.7'/%3E%3C/svg%3E">
<style>
:root{{--bg:#0b0e14;--panel:#141a24;--line:#232c3b;--text:#dbe4f0;--dim:#8494ab;
--accent:#5eead4;--warn:#f0a35e;font-size:15px}}
@media (prefers-color-scheme: light){{:root{{--bg:#f5f7fa;--panel:#fff;--line:#dde4ee;
--text:#1a2333;--dim:#5c6b82;--accent:#0d9488;--warn:#b45309}}}}
*{{box-sizing:border-box}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);
color:var(--text);font-family:ui-sans-serif,system-ui,Segoe UI,sans-serif}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:14px;
padding:1.8rem;width:min(94vw,26rem)}}
h1{{font-size:1.15rem;margin:.2rem 0 1rem}}h1 span{{color:var(--accent)}}
h1 svg{{vertical-align:-4px;margin-right:.3rem}}
label{{display:block;font-size:.8rem;color:var(--dim);margin:.7rem 0 .25rem}}
input{{width:100%;font:inherit;color:inherit;background:var(--bg);
border:1px solid var(--line);border-radius:8px;padding:.55rem .7rem}}
input:focus{{outline:2px solid var(--accent);outline-offset:-1px}}
button{{width:100%;margin-top:1.2rem;font:inherit;cursor:pointer;border-radius:8px;
padding:.6rem;border:1px solid transparent;background:var(--accent);color:#04211c;
font-weight:600}}
.err{{background:color-mix(in srgb,var(--warn) 16%,transparent);border:1px solid var(--warn);
color:var(--warn);border-radius:8px;padding:.5rem .7rem;font-size:.85rem;margin-bottom:1rem}}
</style></head><body>
<form class="card" method="post" action="/login">
<h1><svg viewBox="0 0 64 64" width="20" height="20"><path d="M12,50 L12,30 Q12,20 21,20 Q30,20 30,30 L30,50 M30,30 Q30,20 39,20 Q48,20 48,30 L48,50" fill="none" stroke="#5eead4" stroke-width="7" stroke-linecap="round"/><circle cx="47" cy="10.5" r="4.5" fill="#5eead4"/><circle cx="56" cy="20" r="3.2" fill="#5eead4" opacity=".85"/><circle cx="57.5" cy="30" r="2.2" fill="#5eead4" opacity=".7"/></svg><span>Mem</span>ry dashboard</h1>
{error}
<label for="account">Account</label>
<input id="account" name="account" autocomplete="username" autofocus>
<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password">
<button type="submit">Sign in</button>
</form></body></html>"""


MCP_ORIGIN_KEY = "memry.mcp_origin"


def _looks_like_mcp(scope: dict) -> bool:
    """Is this Streamable HTTP, or a browser asking for the dashboard?

    The dashboard root is GET-only, so POST (a JSON-RPC message) and DELETE
    (session teardown) at the root can only be MCP. A GET is MCP only when it
    opens the server-to-client event stream, which browsers never ask for.
    """
    method = scope.get("method", "")
    if method in ("POST", "DELETE"):
        return True
    if method != "GET":
        return False
    accept = ""
    for key, value in scope.get("headers", []):
        if key.decode("latin-1").lower() == "accept":
            accept = value.decode("latin-1").lower()
            break
    return "text/event-stream" in accept and "text/html" not in accept


class _NormalizeMcpPath:
    """``/mcp``, ``/mcp/`` and the domain root are one endpoint.

    Left alone, Starlette's router answers ``/mcp`` with a 307 to ``/mcp/``.
    Clients that drop the Authorization header across a redirect (VS Code and
    other SDK MCP clients do, especially when a proxy makes it cross-scheme)
    then arrive unauthenticated and see a 401. Rewrite instead of redirect.

    The root rewrite covers a second field failure. Connector UIs ask for a
    server URL and people paste the site they already have open, without the
    ``/mcp`` suffix. OAuth then completes - the metadata documents live at the
    root - and the handshake that follows lands on the dashboard route, which
    answers POST with 405. The client reports only that connecting failed
    (ChatGPT turns it into a 424 on its own callback), with nothing in the
    error naming the missing path. Serving the handshake from the root makes
    the URL people actually paste work.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path")
            if path == "/mcp":
                scope = dict(scope, path="/mcp/", raw_path=b"/mcp/")
            elif path in ("", "/") and _looks_like_mcp(scope):
                scope = dict(scope, path="/mcp/", raw_path=b"/mcp/")
                # remembered so an unauthenticated reply can point at the
                # metadata document for the URL the client actually configured
                scope[MCP_ORIGIN_KEY] = "/"
        await self.app(scope, receive, send)


#: The filters the REST endpoints read (``memry.filters.Filters.parse``), by
#: name in a search's or a context's body and in a listing's query string.
#: The agent tools take ``when`` and ``about`` alone; these add the finer
#: ones for scripts and the dashboard.
FILTER_KEYS = ("when", "about", "happened", "said", "entity", "entity_type", "tag",
               "contains", "memory_type")


def seconds_until_upkeep(at: str) -> float:
    """Seconds from now until the next HH:MM in UTC; a malformed value
    falls back to 02:05."""
    try:
        hour, minute = (int(part) for part in at.strip().split(":"))
        datetime.now(timezone.utc).replace(hour=hour, minute=minute)
    except ValueError:
        hour, minute = 2, 5
    now = datetime.now(timezone.utc)
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()



def create_app(
    store: MemoryStore | None = None, *, accounts: AccountStore | None = None
) -> Starlette:
    store = store or MemoryStore()
    api_key = store.config.api_key
    tenants = {t.api_key: t.name for t in store.config.tenants}
    default_user = store.config.default_user_id
    accounts = accounts or AccountStore(
        store.config.auth_db_path or default_auth_db_path(store.config.db_path)
    )
    # OAuth needs a public issuer URL to put in its metadata; without one there
    # is nothing coherent to advertise, so the endpoints simply do not exist.
    public_url = (store.config.public_url or "").rstrip("/")
    oauth = MemryOAuthProvider(accounts, public_url=public_url) if public_url else None
    enrichment_worker = EnrichmentWorker(store)
    mcp = create_server(
        store,
        enrichment_worker=enrichment_worker,
        manage_enrichment_worker=False,
    )
    mcp.settings.streamable_http_path = "/"
    mcp_app = mcp.streamable_http_app()
    # About: the server's start, and the response times of recent requests
    response_window = ResponseWindow()
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()

    def _unauthorized() -> JSONResponse:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    owners_named: set[tuple[str, str]] = set()

    def _account_principal(account) -> Principal:
        principal = Principal(
            name=account.name,
            default_user=default_user,
            admin=account.is_admin,
            fixed_user=(
                default_user
                if account.is_admin
                else f"{account.name}::{default_user}"
            ),
        )
        # The account's name is where the store owner's entity name starts.
        if (principal.fixed_user, account.name) not in owners_named:
            store.set_owner_name(principal.fixed_user, account.name)
            owners_named.add((principal.fixed_user, account.name))
        return principal

    def resolve_principal(token: str) -> Principal | None:
        """Map a bearer token to who it acts as, or None to reject it.

        Shared by REST and MCP so both transports agree on identity; there is
        no second implementation to drift.
        """
        if not api_key and not tenants and accounts.is_empty():
            return ADMIN  # open mode: bind privately or set keys
        if api_key and token == api_key:
            return ADMIN
        if token in tenants:
            return Principal(name=tenants[token], default_user=default_user)
        account = accounts.account_for_key(token)
        if account is not None:
            return _account_principal(account)
        if oauth is not None:
            granted = oauth.verify_access_token(token)
            if granted is not None and granted.subject:
                account = accounts.get_by_name(granted.subject)
                if account is not None and not account.disabled:
                    return _account_principal(account)
        return None

    def _is_configured_key(value: str) -> bool:
        """Is this URL segment actually one of our keys?

        Deliberately stricter than resolve_principal, which returns admin for
        anything in open mode: without that distinction an open server would
        strip the first path segment of every /mcp request as if it were a key.
        """
        if not value:
            return False
        return (
            value == api_key
            or value in tenants
            or accounts.account_for_key(value) is not None
        )

    def _bearer(request: Request) -> str:
        header = request.headers.get("authorization", "")
        return header[7:].strip() if header.lower().startswith("bearer ") else ""

    def _session_principal(request: Request) -> Principal | None:
        """Principal from a dashboard session cookie, if any.

        This is the browser's path: humans log in once at /login and ride a
        cookie, instead of pasting an API key into every session. Programmatic
        clients keep using the bearer header and never touch this.
        """
        row = accounts.resolve_session(request.cookies.get(SESSION_COOKIE, ""))
        if row is None:
            return None
        _, name = row
        account = accounts.get_by_name(name) if name else None
        return _account_principal(account) if account is not None else None

    def _authenticate(request: Request) -> Principal | None:
        """Who this request acts as: bearer token first, then session cookie."""
        if not api_key and not tenants and accounts.is_empty():
            return ADMIN  # open mode
        token = _bearer(request)
        if token:
            principal = resolve_principal(token)
            if principal is not None:
                return principal
        return _session_principal(request)

    def _p(request: Request) -> Principal:
        return request.state.principal

    def guarded(handler):
        async def wrapper(request: Request) -> Response:
            principal = _authenticate(request)
            if principal is None:
                return _unauthorized()
            request.state.principal = principal
            return await handler(request)

        return wrapper

    # -- dashboard login / session ---------------------------------------
    def _set_session(response: Response, request: Request, account: str) -> None:
        token = accounts.create_session(account)
        response.set_cookie(
            SESSION_COOKIE, token,
            max_age=SESSION_TTL, httponly=True, samesite="lax",
            secure=request.url.scheme == "https",
        )

    def _login_error(message: str) -> HTMLResponse:
        return HTMLResponse(
            _DASH_LOGIN_PAGE.format(error=f'<div class="err">{html.escape(message)}</div>'),
            status_code=401,
        )

    async def login_form(request: Request) -> Response:
        if _authenticate(request) is not None:
            return RedirectResponse("/", status_code=302)
        return HTMLResponse(_DASH_LOGIN_PAGE.format(error=""))

    async def login_submit(request: Request) -> Response:
        form = await request.form()

        name = str(form.get("account", "")).strip()
        password = str(form.get("password", ""))
        account = accounts.get_by_name(name) if name else None
        if account is None or account.disabled or not account.check_password(password):
            # one message for any failure: no probing which accounts exist
            return _login_error("Wrong account or password.")
        resp = RedirectResponse("/", status_code=302)
        _set_session(resp, request, account.name)
        return resp

    async def logout(request: Request) -> Response:
        accounts.delete_session(request.cookies.get(SESSION_COOKIE, ""))
        resp = RedirectResponse("/login", status_code=302)
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # -- handlers ---------------------------------------------------------
    async def dashboard(request: Request) -> Response:
        principal = _authenticate(request)
        if principal is None:
            return RedirectResponse("/login", status_code=302)
        who = principal.name or "admin"
        return HTMLResponse(_DASHBOARD.replace("__WHOAMI__", html.escape(who)).replace(
            "__NAMED_TYPES__", json.dumps(list(NAMED_ENTITY_TYPES))))

    async def health(request: Request) -> Response:
        from . import __version__

        # Version is public on purpose: it lets anyone (and the deploy script)
        # confirm which release a server actually runs.
        return JSONResponse(
            {"status": "ok", "service": "memry", "version": __version__}
        )

    def _memory_or_error(request: Request) -> tuple[Any, Response | None]:
        memory = store.get(
            request.path_params["memory_id"], owner_prefix=_p(request).prefix
        )
        if memory is None:
            return None, JSONResponse({"error": "not found"}, status_code=404)
        return memory, None

    def _parse_categories(value: Any) -> list[str] | None:
        if not value:
            return None
        if isinstance(value, str):
            return [c.strip() for c in value.split(",") if c.strip()]
        return [str(c) for c in value]

    def _resolve_entity_filter(
        request: Request, value: Any
    ) -> tuple[str | list[str] | None, Response | None]:
        """Resolve one entity filter or several, checking ownership on each.

        A list must not weaken the check: every id is verified, so a caller
        cannot smuggle another account's entity in beside one of their own.
        """
        if not value:
            return None, None
        many = isinstance(value, (list, tuple))
        raw = [str(v) for v in value if v] if many else [str(value)]
        if not raw:
            return None, None
        resolved: list[str] = []
        for candidate in raw:
            entity_id = store.backend.resolve_entity_id(candidate)
            entity = store.backend.get_entity(entity_id) if entity_id else None
            if entity is None or not _p(request).owns(entity.user_id):
                return None, JSONResponse(
                    {"error": "entity not found"}, status_code=404
                )
            resolved.append(entity.id)
        return (resolved if many else resolved[0]), None

    def _memory_payload(memory) -> dict[str, Any]:
        data = memory.model_dump()
        # Occurrence time, beside the record's own timestamps. `when` is what
        # is stored; `next_occurrence` is the day it next falls on, which a
        # client would otherwise have to work out from the recurrence itself.
        when = parse_when((memory.metadata or {}).get("when"))
        data["when"] = when
        upcoming = next_occurrence(when) if when else None
        data["next_occurrence"] = upcoming.isoformat() if upcoming else None
        # the things it is about: the named ones, then its tags (topic
        # entities) in the order the memory lists them
        listed = {str(tag).strip().casefold(): i for i, tag in enumerate(memory.categories)}
        data["entity_links"] = [
            {
                "id": entity.id,
                "name": entity.name,
                "entity_type": entity.entity_type,
            }
            for entity in sorted(
                store.backend.entities_of_memory(memory.id, kind="any"),
                key=lambda entity: listed.get(entity.normalized, len(listed))
                if entity.entity_type == TOPIC_TYPE else -1)
        ]
        return data

    def _filters(source: Any, query: str = "") -> tuple[Filters | None, Response | None, bool]:
        """The filters a request names (``FILTER_KEYS``), the phrases quoted
        in its query among the exact ones, and whether it named any (which
        a search answers as an object rather than a list). A malformed value
        is a 400 that says what the parameter accepts."""
        named = any(source.get(key) for key in FILTER_KEYS)
        try:
            filters = Filters.parse(query=query, **{key: source.get(key) or ""
                                                    for key in FILTER_KEYS})
        except ValueError as exc:
            return None, JSONResponse({"error": str(exc)}, status_code=400), named
        return filters, None, named

    def _asked(filters: Filters) -> tuple[Any, Any] | None:
        period = filters.period
        return (period.start, period.end) if period is not None else None

    def _filtered_memory(memory, asked) -> dict[str, Any]:
        """``_memory_payload`` with "happened" as a filtered search reads it:
        a month or a year coarser than the time asked about written as one
        ("happened 2025-04 (month)")."""
        data = _memory_payload(memory)
        happened = describe_when_asked((memory.metadata or {}).get("when"), *(asked or (None, None)))
        if happened:
            data["happened"] = happened
        return data

    async def list_memories(request: Request) -> Response:
        q = request.query_params
        entity_id, error = _resolve_entity_filter(request, q.get("entity_id"))
        if error:
            return error
        filters, error, named = _filters(q)
        if error:
            return error
        if named:
            # A name found nowhere is a 404 that says so with the names
            # close to it, as an unknown entity_id is: never a silently
            # unfiltered list. A partly unknown list says it in a header.
            user_id = _p(request).namespace(q.get("user_id"))
            filters = await run_in_threadpool(partial(
                store.resolve_filters, filters, user_id=user_id,
                agent_id=q.get("agent_id"), owner_prefix=_p(request).prefix))
            if filters.matches_nothing and filters.notes:
                return JSONResponse({"error": " ".join(filters.notes)}, status_code=404)
            memories = await run_in_threadpool(partial(
                store.get_all, user_id=user_id, agent_id=q.get("agent_id"),
                run_id=q.get("run_id"), include_invalid=q.get("include_invalid") == "true",
                limit=int(q.get("limit", "100")), offset=int(q.get("offset", "0")),
                categories=_parse_categories(q.get("categories")), entity_id=entity_id,
                since=q.get("since") or None, until=q.get("until") or None,
                when_since=q.get("when_since") or None, when_until=q.get("when_until") or None,
                filters=filters))
            asked = _asked(filters)
            headers = {"X-Memry-Note": " ".join(filters.notes)} if filters.notes else None
            return JSONResponse([_filtered_memory(m, asked) for m in memories], headers=headers)
        memories = store.get_all(
            user_id=_p(request).namespace(q.get("user_id")),
            agent_id=q.get("agent_id"),
            run_id=q.get("run_id"),
            include_invalid=q.get("include_invalid") == "true",
            limit=int(q.get("limit", "100")),
            offset=int(q.get("offset", "0")),
            categories=_parse_categories(q.get("categories")),
            entity_id=entity_id,
            since=q.get("since") or None,
            until=q.get("until") or None,
            when_since=q.get("when_since") or None,
            when_until=q.get("when_until") or None,
        )
        return JSONResponse([_memory_payload(memory) for memory in memories])

    async def create_memory(request: Request) -> Response:
        body = await request.json()
        content = body.get("messages") or body.get("content")
        if not content:
            return JSONResponse({"error": "content or messages required"}, status_code=400)
        if not isinstance(content, str) and not (
                isinstance(content, list) and all(isinstance(m, dict) for m in content)):
            return JSONResponse(
                {"error": "content is a text, messages a list of {role, content} objects"},
                status_code=400)
        # `said_at`: the day the content was said, for content said on another
        # day (an import, an earlier conversation). It is the save's time and
        # the day extraction reads "yesterday" against; malformed or after
        # today is refused (models.parse_said_at).
        from .models import parse_said_at

        try:
            said = parse_said_at(body.get("said_at"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        dated: dict[str, Any] = (
            {"created_at": said.isoformat(timespec="seconds"), "now": said} if said else {}
        )
        # Writes always land in a concrete namespace: an omitted user_id
        # defaults to config.default_user_id instead of storing NULL, which
        # no scoped read (dashboard, clients) would ever find again. Reads
        # keep None = "all users" as the admin view.
        # Store calls that hit LLM/embedding providers run in the threadpool:
        # blocking the event loop would stall every other request for the
        # duration of a provider round-trip.
        user_id = _p(request).namespace(body.get("user_id")) or default_user
        infer = bool(body.get("infer", True))
        # `defer` returns as soon as the text is durably stored and lets the
        # enrichment worker extract, reconcile and link afterwards. Extraction
        # is several provider round-trips, so a caller that waits for it sits
        # there for seconds to save one note. The text is searchable either way.
        # Messages keep one turn each with its speaker, as without `defer`.
        if infer and bool(body.get("defer")) and store.llm.available:
            result = await run_in_threadpool(partial(
                store.add_deferred,
                content,
                user_id=user_id,
                agent_id=body.get("agent_id"),
                run_id=body.get("run_id"),
                metadata=body.get("metadata"),
                importance=float(body.get("importance", 0.5)),
                categories=body.get("categories"),
                **dated,
            ))
            return JSONResponse(result.model_dump(), status_code=202)
        result = await run_in_threadpool(partial(
            store.add,
            content,
            user_id=user_id,
            agent_id=body.get("agent_id"),
            run_id=body.get("run_id"),
            metadata=body.get("metadata"),
            infer=infer,
            memory_type=body.get("memory_type", "semantic"),
            importance=float(body.get("importance", 0.5)),
            categories=body.get("categories"),
            **dated,
        ))
        return JSONResponse(result.model_dump(), status_code=201)

    async def get_memory(request: Request) -> Response:
        memory, error = _memory_or_error(request)
        return error or JSONResponse(_memory_payload(memory))

    async def patch_memory(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        body = await request.json()
        try:
            memory = await run_in_threadpool(partial(
                store.update,
                request.path_params["memory_id"],
                content=body.get("content"),
                importance=body.get("importance"),
                categories=body.get("categories"),
                metadata=body.get("metadata"),
                owner_prefix=_p(request).prefix,
            ))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        return JSONResponse(_memory_payload(memory))

    async def delete_memory(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        hard = request.query_params.get("hard") == "true"
        store.delete(
            request.path_params["memory_id"], hard=hard, owner_prefix=_p(request).prefix
        )
        return JSONResponse({"deleted": True, "hard": hard})

    async def forgotten_memories(request: Request) -> Response:
        rows = await run_in_threadpool(partial(
            store.forgotten,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
            limit=int(request.query_params.get("limit", 200)),
        ))
        return JSONResponse([
            {
                "memory": _memory_payload(row["memory"]),
                "forgotten_at": row["forgotten_at"],
                "actor": row["actor"],
                "reason": row["reason"],
                "trigger": row.get("trigger"),
            }
            for row in rows
        ])

    async def unforget_memory(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        try:
            restored = await run_in_threadpool(partial(
                store.unforget,
                request.path_params["memory_id"],
                owner_prefix=_p(request).prefix,
            ))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"restored": restored})

    async def replaced_memories(request: Request) -> Response:
        rows = await run_in_threadpool(partial(
            store.replaced,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
            limit=int(request.query_params.get("limit", 200)),
        ))
        return JSONResponse([
            {
                "memory": _memory_payload(row["memory"]),
                "replaced_at": row["replaced_at"],
                "replacement": (
                    _memory_payload(row["replacement"])
                    if row["replacement"] is not None else None
                ),
                "reason": row["reason"],
                "actor": row["actor"],
                "contradiction": row["contradiction"],
                "split": row["split"],
                "parts": [_memory_payload(part) for part in row["parts"]],
            }
            for row in rows
        ])

    async def undo_replacement(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        body = await request.json() if await request.body() else {}
        try:
            restored = await run_in_threadpool(partial(
                store.undo_replacement,
                request.path_params["memory_id"],
                keep_new=bool(body.get("keep_new", False)),
                owner_prefix=_p(request).prefix,
            ))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"restored": restored})

    async def purge_memory(request: Request) -> Response:
        """Permanently delete a memory that was already forgotten.

        Separate from DELETE on purpose: that one is reversible in the sense
        that the record survives and stays inspectable, this one is not.
        """
        _, error = _memory_or_error(request)
        if error:
            return error
        try:
            purged = await run_in_threadpool(partial(
                store.purge,
                request.path_params["memory_id"],
                owner_prefix=_p(request).prefix,
            ))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"purged": purged})

    async def memory_history(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        events = store.history(
            request.path_params["memory_id"], owner_prefix=_p(request).prefix
        )
        return JSONResponse([e.model_dump() for e in events])

    async def list_categories_route(request: Request) -> Response:
        q = request.query_params
        user_id = _p(request).namespace(q.get("user_id"))
        cats = await run_in_threadpool(partial(
            store.categories,
            user_id=user_id,
            agent_id=q.get("agent_id"),
            run_id=q.get("run_id"),
        ))
        return JSONResponse(cats)

    async def knowledge_map_route(request: Request) -> Response:
        """All active map aggregates, without memory text or card pagination.
        ``kind=any`` draws tags too, as entities of the type "topic"."""
        q = request.query_params
        kind = q.get("kind") or "named"
        if kind not in ("named", "any"):
            return JSONResponse({"error": "kind is named or any"}, status_code=400)
        data = await run_in_threadpool(partial(
            store.knowledge_map,
            user_id=_p(request).namespace(q.get("user_id")),
            agent_id=q.get("agent_id"),
            run_id=q.get("run_id"),
            kind=kind,
        ))
        return JSONResponse(data)

    async def consolidate_route(request: Request) -> Response:
        """Preview or apply memory consolidation for the caller's namespace.

        Defaults to a dry run: the dashboard shows every proposed merge, with
        the exact text that would replace the group, before anything changes.
        """
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.consolidate_memories,
            user_id=_p(request).namespace(body.get("user_id")),
            threshold=float(body.get("threshold") or 0.90),
            apply=bool(body.get("apply")),
            # the dashboard sends back only the groups the user ticked
            only=body.get("only") or None,
        ))
        return JSONResponse(result)

    async def maintenance_toggle_route(request: Request) -> Response:
        """Switch an automatic pass on or off, effective from the next cycle.

        Persisted in the store's meta table, so a dashboard toggle survives
        restarts instead of silently reverting to the env-var default.
        """
        body = await request.json()
        key = str(body.get("key", ""))
        ok = await run_in_threadpool(partial(
            store.set_maintenance_enabled, key, bool(body.get("enabled"))
        ))
        if not ok:
            return JSONResponse({"error": "unknown pass"}, status_code=400)
        return JSONResponse({"key": key, "enabled": store.maintenance_enabled(key)})

    async def entity_review_route(request: Request) -> Response:
        """AI review of concept-type entity names: which are not referents.

        A separate POST because it spends LLM tokens; the mechanical tier ships
        free with the maintenance status.
        """
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.entity_junk,
            user_id=_p(request).namespace(body.get("user_id")),
            judge=True,
        ))
        return JSONResponse(result)

    async def remove_entities_route(request: Request) -> Response:
        body = await request.json()
        ids = [str(i) for i in body.get("ids", []) if i]
        if not ids:
            return JSONResponse({"error": "ids required"}, status_code=400)
        if body.get("preserve_as_tag") is True:
            if len(ids) != 1:
                return JSONResponse(
                    {"error": "tag preservation requires exactly one entity"},
                    status_code=400,
                )
            result = await run_in_threadpool(partial(
                store.remove_entity_preserving_tag,
                ids[0],
                owner_prefix=_p(request).prefix,
            ))
            return JSONResponse(result)
        removed = await run_in_threadpool(partial(
            store.remove_entities, ids, owner_prefix=_p(request).prefix,
        ))
        return JSONResponse({"removed": removed})

    async def retired_entities_route(request: Request) -> Response:
        """Names that were removed and are still recoverable."""
        rows = await run_in_threadpool(partial(
            store.retired_entities,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
            limit=int(request.query_params.get("limit", 200)),
        ))
        return JSONResponse(rows)

    async def restore_entities_route(request: Request) -> Response:
        body = await request.json()
        ids = [str(i) for i in body.get("ids", []) if i]
        if not ids:
            return JSONResponse({"error": "ids required"}, status_code=400)
        restored = await run_in_threadpool(partial(
            store.restore_entities, ids, owner_prefix=_p(request).prefix,
        ))
        return JSONResponse({"restored": restored})

    async def merges_route(request: Request) -> Response:
        """Merges of two entities that can be undone, with what decided each."""
        rows = await run_in_threadpool(partial(
            store.merges,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
            limit=int(request.query_params.get("limit", 200)),
        ))
        return JSONResponse(rows)

    async def unmerge_route(request: Request) -> Response:
        """Undo the merges of these merged-away entities; a merge that cannot be
        undone is listed with the reason."""
        body = await request.json()
        ids = [str(i) for i in body.get("ids", []) if i]
        if not ids:
            return JSONResponse({"error": "ids required"}, status_code=400)
        results = [await run_in_threadpool(partial(
            store.undo_merge, entity_id, owner_prefix=_p(request).prefix,
        )) for entity_id in ids]
        return JSONResponse({
            "undone": sum(1 for result in results if result["undone"]),
            "refused": {entity_id: result["reason"]
                        for entity_id, result in zip(ids, results) if not result["undone"]},
        })

    async def maintenance_status_route(request: Request) -> Response:
        """What the automatic passes are, when they last ran, and their settings.

        Background work that silently rewrites a user's memory is not
        acceptable; this is the window into it.
        """
        user_id = _p(request).namespace(request.query_params.get("user_id"))
        every = store.config.dedup_interval_days

        def entry(key: str, label: str, detail: str, **extra: Any) -> dict[str, Any]:
            return {
                "key": key, "label": label, "detail": detail,
                "automatic": store.maintenance_enabled(key),
                # a pass its config switch holds off has no toggle to offer
                "toggleable": store.pass_allowed(key),
                "run_url": f"/api/v1/maintenance/run/{key}",
                "last": store.last_pass_run(key, user_id),
                **extra,
            }

        queue = await run_in_threadpool(partial(store.upkeep_queue, user_id=user_id))
        return JSONResponse({
            "namespace": user_id,
            "paused": store.upkeep_paused(),
            "queue": queue,
            "passes": [
                entry(
                    "dedup_entities", "Entity self-healing",
                    "Merges duplicate people and things once the evidence is "
                    "clear, drops entities nothing references, removes names "
                    "that cannot be entities at all, and asks the model which "
                    "concept names are not things; those wait for you above.",
                    interval_days=every, needs_llm=False,
                ),
                entry(
                    "structure", "Entity structure",
                    "Records where each part belongs (a stated part-of relation, "
                    "or the judge's answer that it is a version or a part of "
                    "another entity) and merges names that are the same thing "
                    "under the same home. Nothing is deleted.",
                    interval_days=every, needs_llm=False,
                ),
                entry(
                    "durability", "How long facts stay relevant (estimate only)",
                    "Records an estimate per memory of whether it matters for days, "
                    "months or years. Nothing acts on it yet: no memory is forgotten "
                    "for its age, and search does not read it. It is kept for a "
                    "planned experiment on relevance per entity. Needs a decision "
                    "provider, and is off unless MEMRY_DURABILITY=1.",
                    needs_decider=True,
                ),
                entry(
                    "consolidation", "Memory consolidation",
                    "Finds memories that record the same fact more than once. "
                    "Word-for-word duplicates are merged on sight; merges the "
                    "model proposed wait for you above. Originals are kept and "
                    "linked, never deleted.",
                    interval_days=every, needs_llm=True,
                ),
            ],
            "llm_available": store.llm.available,
            "decider": store.decider.name,
            "decider_available": store.decider.available,
            "merge_gate": store.merge_gate(),
            "embedding_model": store.embedder.model_id,
            "entity_junk": await run_in_threadpool(partial(
                store.entity_junk, user_id=user_id)),
        })

    async def maintenance_count_route(request: Request) -> Response:
        """How many rows wait under Upkeep. Cheap: the dashboard asks on every load."""
        count = await run_in_threadpool(partial(
            store.upkeep_count,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
        ))
        return JSONResponse({"count": count})

    async def maintenance_pause_route(request: Request) -> Response:
        """Stop every automatic pass until resumed. One switch, persisted."""
        body = await request.json()
        await run_in_threadpool(partial(store.set_upkeep_paused, bool(body.get("paused"))))
        return JSONResponse({"paused": store.upkeep_paused()})

    async def maintenance_run_route(request: Request) -> Response:
        """Run one pass now, with the same code the scheduler runs."""
        key = request.path_params["key"]
        body = await request.json() if await request.body() else {}
        user_id = _p(request).namespace(body.get("user_id"))
        if key == "screen":
            # The name screen on its own: it notes a verdict on each entity and
            # removes nothing, so it is safe to run apart from self-healing.
            result = await run_in_threadpool(partial(
                store.run_name_screen, user_id=user_id,
                limit=int(body.get("limit") or 0) or None))
            return JSONResponse(result)
        if key == "when":
            # Not a scheduled pass: a one-time read of occurrence times out of
            # memories that predate them, run by hand and resumable.
            limit = body.get("limit")
            result = await run_in_threadpool(partial(
                store.backfill_when,
                user_id=user_id,
                dry_run=bool(body.get("dry_run")),
                limit=int(limit) if limit else None,
            ))
            return JSONResponse(result)
        if key not in store._MAINTENANCE_KEYS:
            return JSONResponse({"error": "unknown pass"}, status_code=404)
        if key == "structure" and body.get("dry_run"):
            # the whole plan, with nothing applied
            result = await run_in_threadpool(partial(
                store.run_structure_pass, user_id=user_id, dry_run=True))
            return JSONResponse(result)
        result = await run_in_threadpool(partial(
            store.run_upkeep_pass, key, user_id=user_id,
        ))
        return JSONResponse(result)

    async def maintenance_decide_route(request: Request) -> Response:
        """Clear one row of the queue: accept or decline."""
        body = await request.json()
        kind = str(body.get("kind") or "")
        raw_ids = body.get("ids") if isinstance(body.get("ids"), list) else [body.get("id")]
        ids = [str(i) for i in raw_ids if i]
        decision = str(body.get("decision") or "")
        if decision not in ("accept", "decline", "other") or not ids:
            return JSONResponse({"error": "kind, id (or ids) and decision required"},
                                status_code=400)
        user_id = _p(request).namespace(body.get("user_id"))
        prefix = _p(request).prefix
        done = 0
        for item_id in ids:
            done += await run_in_threadpool(partial(
                store.decide_upkeep, kind, item_id, decision,
                user_id=user_id, owner_prefix=prefix,
            ))
        return JSONResponse({"ok": done == len(ids), "kind": kind, "done": done},
                            status_code=200 if done == len(ids) else 409)

    async def durability_route(request: Request) -> Response:
        """Score how long each memory is worth keeping. Feeds forgetting."""
        body = await request.json() if await request.body() else {}
        outcome = await run_in_threadpool(partial(
            store.score_memory_durability,
            user_id=_p(request).namespace(body.get("user_id")),
        ))
        return JSONResponse(outcome)

    async def relations_route(request: Request) -> Response:
        rels = await run_in_threadpool(partial(
            store.relations,
            user_id=_p(request).namespace(request.query_params.get("user_id")),
            limit=int(request.query_params.get("limit", "500")),
        ))
        return JSONResponse([r.model_dump() for r in rels])

    async def backfill_relations_route(request: Request) -> Response:
        """One-time: extract typed relations from existing memories. Cheap and
        resumable (only 2+ entity memories, one small call each, marked done)."""
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.backfill_relations,
            user_id=_p(request).namespace(body.get("user_id")),
        ))
        return JSONResponse(result)

    async def backfill_entity_types_route(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.backfill_entity_types,
            user_id=_p(request).namespace(body.get("user_id")),
        ))
        return JSONResponse(result)

    async def repair_dates_route(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.repair_updated_at,
            user_id=_p(request).namespace(body.get("user_id")),
        ))
        return JSONResponse(result)

    async def restore_context_route(request: Request) -> Response:
        """One-time: give memories back the context label of their saves.
        ``{"dry_run": true}`` counts without writing."""
        body = await request.json() if await request.body() else {}
        result = await run_in_threadpool(partial(
            store.restore_context_labels,
            user_id=_p(request).namespace(body.get("user_id")),
            dry_run=bool(body.get("dry_run")),
        ))
        return JSONResponse(result)

    async def split_memories_route(request: Request) -> Response:
        """Split each memory in use that holds several facts into one memory
        per fact (the text model is asked about each memory of more than one
        sentence). ``{"dry_run": true}`` asks and writes nothing;
        ``min_words`` narrows the run. A split is undone under Archive
        (``/memories/{id}/undo-replacement``).

        The answer is ``MemoryStore.split_memories``'s summary: ``user``,
        ``dry_run``, the counts ``in_use``, ``candidates``, ``one_fact``,
        ``split`` and ``facts``, the memories kept whole and why (``no_entity``:
        a fact would keep none of the memory's entities; ``lost_entity``: an
        entity would be on no fact; ``no_subject``: a fact would not state its
        subject; ``lossy``: the facts would lose a detail), ``failed``, and
        ``splits``: one entry per memory split or kept, with ``memory_id``,
        ``content``, ``facts``, ``about`` (the entity ids each fact keeps),
        ``labels`` (each id as a person reads it), ``not_split`` (the reason,
        when kept) and ``memory_ids`` (the facts made, when written). The
        dashboard shows no run of it; a split it made is listed under
        Archive. 409 when no text model is configured, or for a real split
        on a backend without transactions."""
        body = await request.json() if await request.body() else {}
        try:
            result = await run_in_threadpool(partial(
                store.split_memories,
                user_id=_p(request).namespace(body.get("user_id")),
                dry_run=bool(body.get("dry_run")),
                min_words=int(body.get("min_words") or 0),
            ))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse(result)

    async def edit_tags_route(request: Request) -> Response:
        """Manual tag curation: rename, merge, or delete a tag across memories.

        {op: "rename", tag, to} | {op: "merge", tags: [...], to} |
        {op: "delete", tag}
        """
        body = await request.json()
        op = body.get("op")
        user_id = _p(request).namespace(body.get("user_id"))
        try:
            if op == "rename":
                changed = await run_in_threadpool(partial(
                    store.rename_tag, body["tag"], body["to"], user_id=user_id))
            elif op == "merge":
                changed = await run_in_threadpool(partial(
                    store.merge_tags, body["tags"], body["to"], user_id=user_id))
            elif op == "delete":
                changed = await run_in_threadpool(partial(
                    store.delete_tag, body["tag"], user_id=user_id))
            else:
                return JSONResponse({"error": "op must be rename|merge|delete"},
                                    status_code=400)
        except (KeyError, TypeError):
            return JSONResponse({"error": "missing fields for op"}, status_code=400)
        return JSONResponse({"op": op, "memories_changed": changed})

    async def export_memories_route(request: Request) -> Response:
        q = request.query_params
        try:
            backup = await run_in_threadpool(partial(
                store.export_backup,
                user_id=_p(request).namespace(q.get("user_id")),
                agent_id=q.get("agent_id"),
                run_id=q.get("run_id"),
            ))
        except NotImplementedError as exc:
            return JSONResponse({"error": str(exc)}, status_code=501)
        return JSONResponse(backup)
    async def import_memories_route(request: Request) -> Response:
        """Restore a lossless backup or accept legacy additive memory rows."""
        body = await request.json()
        principal = _p(request)
        if isinstance(body, dict) and body.get("format") == "memry-backup":
            try:
                result = await run_in_threadpool(partial(
                    store.import_backup, body, owner_prefix=principal.prefix
                ))
            except NotImplementedError as exc:
                return JSONResponse({"error": str(exc)}, status_code=501)
            except ValueError as exc:
                status = 409 if "conflict" in str(exc).lower() else 400
                return JSONResponse({"error": str(exc)}, status_code=status)
            return JSONResponse(result, status_code=201 if result["inserted"] else 200)
        rows = body if isinstance(body, list) else body.get("memories")
        if not isinstance(rows, list) or not rows:
            return JSONResponse(
                {"error": "provide a JSON array of rows or {\"memories\": [...]}"},
                status_code=400,
            )
        default_uid = None if isinstance(body, list) else body.get("user_id")
        sanitized = [
            {**row, "user_id": principal.namespace(row.get("user_id") or default_uid)}
            for row in rows
            if isinstance(row, dict)
        ]
        result = await run_in_threadpool(partial(
            store.import_verbatim,
            sanitized,
            user_id=principal.namespace(default_uid) or default_user,
        ))
        return JSONResponse(result, status_code=201)

    async def distill_memory(request: Request) -> Response:
        _, error = _memory_or_error(request)
        if error:
            return error
        try:
            result = await run_in_threadpool(
                partial(
                    store.distill,
                    request.path_params["memory_id"],
                    owner_prefix=_p(request).prefix,
                )
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:  # LLM/provider failure: report, don't 500
            return JSONResponse(
                {"error": f"distillation failed: {exc}"}, status_code=502
            )
        if result is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(result.model_dump())

    async def search(request: Request) -> Response:
        body = await request.json()
        entity_id, error = _resolve_entity_filter(request, body.get("entity_id"))
        if error:
            return error
        query = body.get("query", "")
        filters, error, named = _filters(body, query)
        if error:
            return error
        found = await run_in_threadpool(partial(
            store.search_filtered,
            query,
            filters,
            user_id=_p(request).namespace(body.get("user_id")),
            agent_id=body.get("agent_id"),
            run_id=body.get("run_id"),
            limit=int(body.get("limit", 10)),
            include_invalid=bool(body.get("include_invalid", False)),
            owner_prefix=_p(request).prefix,
            legacy={
                "categories": _parse_categories(body.get("categories")),
                "entity_id": entity_id,
                "since": body.get("since") or None,
                "until": body.get("until") or None,
                "when_since": body.get("when_since") or None,
                "when_until": body.get("when_until") or None,
            },
        ))
        asked = _asked(found.filters)
        rows = [
            {"memory": _filtered_memory(r.memory, asked) if named else _memory_payload(r.memory),
             "score": r.score, "signals": r.signals,
             "evidence": [turn.model_dump() for turn in r.evidence]}
            for r in found.results
        ]
        if not named:
            return JSONResponse(rows)
        payload: dict[str, Any] = {"results": rows, "filters": found.filters.applied()}
        if found.note:
            payload["note"] = found.note
        if found.nearest:
            payload["nearest"] = [{"memory": _filtered_memory(m, asked), "days": days,
                                   "side": side} for m, days, side in found.nearest]
        return JSONResponse(payload)

    async def context(request: Request) -> Response:
        body = await request.json()
        query = body.get("query", "")
        filters, error, _ = _filters(body, query)
        if error:
            return error
        ctx = await run_in_threadpool(partial(
            store.reconstruct_context,
            query,
            user_id=_p(request).namespace(body.get("user_id")),
            agent_id=body.get("agent_id"),
            run_id=body.get("run_id"),
            token_budget=int(body.get("token_budget", 1200)),
            filters=filters if filters.active else None,
            owner_prefix=_p(request).prefix,
        ))
        return JSONResponse(ctx.model_dump())

    async def stats(request: Request) -> Response:
        data = await run_in_threadpool(store.stats)
        principal = _p(request)
        if principal.prefix is not None:
            # Counted for this account in the store. Loading every account's
            # memories to count one's own was slow, and wrong past 100,000.
            mine = await run_in_threadpool(
                partial(store.count_memories, owner_prefix=principal.prefix)
            )
            # Server-wide facts (which models are configured) are not another
            # account's data, and the About panel needs them; omitting them was
            # what rendered "llm undefined" in the dashboard.
            data = {
                "backend": data.get("backend"),
                "tenant": principal.name,
                "active_memories": mine["active"],
                "invalidated_memories": mine["invalidated"],
                "forgotten_memories": mine["forgotten"],
                "llm": data.get("llm"),
                "embedder": data.get("embedder"),
                "merge_gate": data.get("merge_gate"),
            }
        return JSONResponse(json.loads(json.dumps(data, default=str)))

    async def about(request: Request) -> Response:
        """Backups, footprint, response times and host, for the About panel.
        An account or tenant gets the version and its own counts only."""
        data = await run_in_threadpool(partial(
            about_payload, store, principal=_p(request), window=response_window,
            started_at=started_at, started_monotonic=started_monotonic,
        ))
        return JSONResponse(data)

    # -- entities ---------------------------------------------------------
    async def list_entities(request: Request) -> Response:
        q = request.query_params
        user_id = _p(request).namespace(q.get("user_id"))
        # ``kind=any`` lists tags too, as entities of type "topic" (the
        # dashboard's name list groups them under that type; they are never
        # hubs); ``kind=topic`` only tags. Named things alone by default.
        kind = q.get("kind") or "named"
        if kind not in ("named", "topic", "any"):
            return JSONResponse({"error": "kind is named, topic or any"}, status_code=400)
        entities = store.entities(
            user_id=user_id,
            include_merged=q.get("include_merged") == "true",
            limit=int(q.get("limit", "100")),
            kind=kind,
        )
        # hub status and home are computed, so they ride along on the payload
        structure = await run_in_threadpool(partial(store.entity_structure, user_id=user_id))
        payload = []
        for entity in entities:
            info = structure.get(entity.id) or {}
            payload.append({**entity.model_dump(), "hub": bool(info.get("hub")),
                            "home": info.get("home"), "memories": info.get("memories", 0)})
        return JSONResponse(payload)

    def _entity_place(entity: Any) -> dict[str, Any]:
        """Where an entity belongs and what belongs to it, from the structure
        rules: computed, so it is never out of step with the evidence."""
        structure = store.entity_structure(user_id=entity.user_id)
        info = structure.get(entity.id) or {}
        names = {e.id: e.name for e in store.entities(
            user_id=entity.user_id, limit=1_000_000, kind="any")}
        parts = sorted(
            ({"id": other_id, "name": names.get(other_id, ""), "hub": other["hub"]}
             for other_id, other in structure.items()
             if (other.get("home") or {}).get("id") == entity.id),
            key=lambda part: (not part["hub"], part["name"].lower()),
        )
        return {"home": info.get("home"), "hub": bool(info.get("hub")),
                "why": info.get("why", ""), "parts": parts}

    async def get_entity(request: Request) -> Response:
        detail = await run_in_threadpool(partial(
            store.entity,
            request.path_params["entity_id"],
            owner_prefix=_p(request).prefix,
        ))
        if detail is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(
            {
                "entity": detail["entity"].model_dump(),
                "aliases": detail["aliases"],
                "mentions": [mention.model_dump() for mention in detail["mentions"]],
                "memories": [_memory_payload(memory) for memory in detail["memories"]],
                "relations": [r.model_dump() for r in detail.get("relations", [])],
                "relation_names": detail.get("relation_names", {}),
                **(await run_in_threadpool(partial(_entity_place, detail["entity"]))),
            }
        )

    async def add_entity_alias(request: Request) -> Response:
        body = await request.json()
        alias = str(body.get("alias", "")).strip()
        if not alias:
            return JSONResponse({"error": "alias required"}, status_code=400)
        entity = store.add_entity_alias(
            request.path_params["entity_id"],
            alias,
            owner_prefix=_p(request).prefix,
        )
        if entity is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse(
            {
                "entity": entity.model_dump(),
                "aliases": store.backend.entity_aliases(entity.id),
            }
        )

    async def rename_entity_route(request: Request) -> Response:
        """Rename an entity (``name``), or give a named one another type
        (``entity_type``), or both."""
        body = await request.json()
        name = str(body.get("name", "")).strip()
        entity_type = str(body.get("entity_type", "")).strip()
        if not name and not entity_type:
            return JSONResponse({"error": "name or entity_type required"}, status_code=400)
        entity_id = request.path_params["entity_id"]
        if entity_type:
            try:
                typed = store.set_entity_type(
                    entity_id, entity_type, owner_prefix=_p(request).prefix)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            if typed is None:
                return JSONResponse({"error": "not found"}, status_code=404)
            if not name:
                return JSONResponse({
                    "entity_id": typed.id,
                    "entity": typed.model_dump(),
                    "aliases": store.backend.entity_aliases(typed.id),
                })
        entity = store.rename_entity(
            entity_id,
            name,
            owner_prefix=_p(request).prefix,
        )
        if entity is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        # A tag renamed to a name merged away lands in that name's survivor,
        # another entity: the id says which one the panel shows now.
        return JSONResponse(
            {
                "entity_id": entity.id,
                "entity": entity.model_dump(),
                "aliases": store.backend.entity_aliases(entity.id),
            }
        )

    async def merge_entities_route(request: Request) -> Response:
        """User-confirmed direct merge: fold merge_id into keep_id."""
        body = await request.json()
        keep_id = str(body.get("keep_id", "")).strip()
        merge_id = str(body.get("merge_id", "")).strip()
        if not keep_id or not merge_id:
            return JSONResponse(
                {"error": "keep_id and merge_id required"}, status_code=400
            )
        if keep_id == merge_id:
            return JSONResponse(
                {"error": "entities must be different"}, status_code=400
            )
        merged = await run_in_threadpool(partial(
            store.merge_entities,
            keep_id,
            merge_id,
            owner_prefix=_p(request).prefix,
        ))
        if not merged:
            return JSONResponse({"error": "not found"}, status_code=404)
        payload = {"merged": True, "keep_id": keep_id, "merge_id": merge_id}
        # A tag folded together with a named thing goes into the thing, even
        # when the tag was the one to keep: say which one is left.
        kept = store.backend.resolve_entity_id(keep_id)
        if kept and kept != keep_id:
            payload["kept_id"] = kept
        return JSONResponse(payload)

    async def list_proposals(request: Request) -> Response:
        """Open merge proposals. ``asked=true`` lists only the pairs Upkeep asks a
        person about, leaving out the pairs Memry compares again on new evidence."""
        q = request.query_params
        user_id = _p(request).namespace(q.get("user_id"))
        if q.get("asked") == "true":
            proposals = store.proposals_for_a_person(user_id)
        else:
            proposals = store.merge_proposals(
                user_id=user_id,
                status=q.get("status", "proposed"),
                limit=int(q.get("limit", "100")),
            )
        return JSONResponse([p.model_dump() for p in proposals])

    def _proposal_guard(request: Request):
        proposal = store.backend.get_proposal(request.path_params["proposal_id"])
        if proposal is None or not _p(request).owns(proposal.user_id):
            return None, JSONResponse({"error": "not found"}, status_code=404)
        return proposal, None

    async def confirm_proposal(request: Request) -> Response:
        proposal, error = _proposal_guard(request)
        if error:
            return error
        ok = store.confirm_merge(proposal.id, owner_prefix=_p(request).prefix)
        return JSONResponse(
            {"confirmed": ok, "proposal_id": proposal.id},
            status_code=200 if ok else 409,
        )

    async def reject_proposal(request: Request) -> Response:
        proposal, error = _proposal_guard(request)
        if error:
            return error
        ok = store.reject_merge(proposal.id, owner_prefix=_p(request).prefix)
        return JSONResponse(
            {"rejected": ok, "proposal_id": proposal.id},
            status_code=200 if ok else 409,
        )

    async def resolve_entities_route(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        outcome = await run_in_threadpool(partial(
            store.resolve_entities,
            user_id=_p(request).namespace(body.get("user_id")),
        ))
        return JSONResponse(outcome)

    # -- OAuth login / consent -------------------------------------------
    def _login_page(request_id: str, client_name: str, error: str = "") -> HTMLResponse:
        return HTMLResponse(_LOGIN_PAGE.format(
            request_id=html.escape(request_id),
            client=html.escape(client_name),
            error=f'<div class="err">{html.escape(error)}</div>' if error else "",
        ))

    async def _client_label(client_id: str) -> str:
        client = await oauth.get_client(client_id)
        name = getattr(client, "client_name", None) if client else None
        return name or client_id

    async def oauth_login_form(request: Request) -> Response:
        request_id = request.query_params.get("request", "")
        pending = oauth.load_pending(request_id)
        if pending is None:
            return HTMLResponse(
                "<p>This sign-in link has expired. Start again from your client.</p>",
                status_code=400,
            )
        return _login_page(request_id, await _client_label(pending[0]))

    async def oauth_login_submit(request: Request) -> Response:
        form = await request.form()
        request_id = str(form.get("request", ""))
        pending = oauth.load_pending(request_id)
        if pending is None:
            return HTMLResponse(
                "<p>This sign-in link has expired. Start again from your client.</p>",
                status_code=400,
            )
        client_id, params = pending
        if form.get("decision") != "approve":
            return RedirectResponse(
                construct_redirect_uri(
                    str(params.redirect_uri),
                    error="access_denied",
                    error_description="the user denied the request",
                    state=params.state,
                ),
                status_code=302,
            )

        account = accounts.get_by_name(str(form.get("account", "")).strip())
        password = str(form.get("password", ""))
        if account is None or account.disabled or not account.check_password(password):
            # one message for every failure: no probing for which accounts exist
            return _login_page(
                request_id,
                await _client_label(client_id),
                "Wrong account or password.",
            )

        redirect = oauth.complete_authorization(request_id, account.name)
        if redirect is None:  # pragma: no cover - consumed concurrently
            return HTMLResponse("<p>Sign-in expired, please retry.</p>", status_code=400)
        return RedirectResponse(redirect, status_code=302)

    async def guarded_mcp_app(scope, receive, send):
        """MCP over HTTP, authenticated exactly like the REST API.

        Tenant keys work here too: the tools derive their namespace from the
        principal published below rather than from their own ``user_id``
        argument, so a tenant is confined on this transport the same way it is
        on /api.

        The key may arrive as ``Authorization: Bearer <key>`` or, for clients
        that cannot send headers (claude.ai custom connectors), embedded in the
        URL as ``/mcp/<key>`` or ``/mcp?key=<key>``."""
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        token = headers.get("authorization", "")
        token = token[7:].strip() if token.lower().startswith("bearer ") else ""
        if not token:
            # scope["path"] is the full path; the mount prefix lives in
            # root_path (ASGI spec), so look at the part after /mcp.
            root = scope.get("root_path", "")
            path = scope.get("path", "")
            sub = path[len(root):] if path.startswith(root) else path
            segments = [s for s in sub.split("/") if s]
            if segments and _is_configured_key(segments[0]):
                token = segments[0]
                # Strip the key segment so the MCP app sees its root path.
                scope = dict(scope)
                scope["path"] = root + "/" + "/".join(segments[1:])
            else:
                query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
                token = (query.get("key") or [""])[0]
        principal = resolve_principal(token)
        if principal is None:
            # RFC 9728: point the client at the protected-resource document so
            # it can discover the authorization server. Without this header a
            # client falls back to guessing /.well-known/oauth-authorization-server
            # and reports the 404 instead of starting the OAuth flow.
            unauthorized_headers = {}
            if public_url:
                # a client configured with the bare site URL treats that as the
                # resource, so point it at the document describing that URL
                suffix = "" if scope.get(MCP_ORIGIN_KEY) == "/" else "/mcp"
                unauthorized_headers["WWW-Authenticate"] = (
                    'Bearer resource_metadata='
                    f'"{public_url}/.well-known/oauth-protected-resource{suffix}"'
                )
            await JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers=unauthorized_headers,
            )(scope, receive, send)
            return
        scope = dict(scope)
        scope[PRINCIPAL_SCOPE_KEY] = principal
        await mcp_app(scope, receive, send)

    async def _maintenance_scheduler() -> None:
        """Periodic per-namespace upkeep: entity self-healing, consolidation
        and, where configured, durability scoring, each on its own interval. Last-run times are persisted (backend meta) so
        restarts don't re-run, and per-cycle work is capped so a many-account
        server spreads LLM cost across cycles. The passes themselves live in
        ``MemoryStore.run_upkeep_cycle`` so the dashboard's "run now" and the
        tests exercise the same code.
        """
        max_per_cycle = 25

        while True:
            # Once a night, at MEMRY_UPKEEP_AT (default 02:05 UTC, before the
            # 03:30 snapshot), never at start: a cycle right after a deploy
            # judged so many entity pairs that it held requests up for a long
            # time.
            await asyncio.sleep(seconds_until_upkeep(os.environ.get("MEMRY_UPKEEP_AT", "02:05")))
            try:
                now = datetime.now(timezone.utc)
                processed = 0
                # the search log's 90 days hold while upkeep is paused too
                await run_in_threadpool(partial(store.prune_search_log, now))
                if not store.upkeep_paused():
                    # No fallback to None when the store is empty: there is
                    # nothing to do. None among the namespaces is the memories
                    # without a user (exact_user); read as every user at
                    # once, its tick compared everyone's memories with each
                    # other's and then did each namespace a second time.
                    for uid in store.backend.distinct_user_ids():
                        if processed >= max_per_cycle:
                            break
                        ran = await run_in_threadpool(partial(
                            store.run_upkeep_cycle, user_id=uid, now=now, exact_user=True
                        ))
                        processed += 1 if ran else 0
            except Exception:  # a scheduler hiccup must never take the server down
                pass
            await asyncio.sleep(60)  # past the minute, so one night runs one cycle

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        maintenance_task: asyncio.Task | None = None
        enrichment_task = asyncio.create_task(enrichment_worker.run())
        # Always started: each cycle consults the runtime switches, so a pass
        # toggled on from the dashboard begins running without a restart.
        maintenance_task = asyncio.create_task(_maintenance_scheduler())
        # The nightly snapshot (memry.snapshot), when MEMRY_SNAPSHOT_DIR is set.
        snapshot_task: asyncio.Task | None = None
        if store.config.snapshot.dir and store.config.db_path != ":memory:":
            snapshot_task = asyncio.create_task(SnapshotScheduler(store.config).run_forever())
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            for task in (enrichment_task, maintenance_task, snapshot_task):
                if task is not None:
                    task.cancel()
            for task in (enrichment_task, maintenance_task, snapshot_task):
                if task is not None:
                    with contextlib.suppress(BaseException):
                        await task

    routes = [
        Route("/", dashboard),
        Route("/health", health),
        Route("/login", login_form, methods=["GET"]),
        Route("/login", login_submit, methods=["POST"]),
        Route("/logout", logout, methods=["GET", "POST"]),
        Route("/api/v1/memories", guarded(list_memories), methods=["GET"]),
        Route("/api/v1/memories", guarded(create_memory), methods=["POST"]),
        # before /{memory_id}, or "forgotten" is read as an id and 404s
        Route("/api/v1/memories/forgotten", guarded(forgotten_memories), methods=["GET"]),
        Route("/api/v1/memories/replaced", guarded(replaced_memories), methods=["GET"]),
        Route("/api/v1/memories/{memory_id}/undo-replacement", guarded(undo_replacement), methods=["POST"]),
        Route("/api/v1/memories/{memory_id}/purge", guarded(purge_memory), methods=["POST"]),
        Route("/api/v1/memories/{memory_id}/unforget", guarded(unforget_memory), methods=["POST"]),
        Route("/api/v1/memories/{memory_id}", guarded(get_memory), methods=["GET"]),
        Route("/api/v1/memories/{memory_id}", guarded(patch_memory), methods=["PATCH"]),
        Route("/api/v1/memories/{memory_id}", guarded(delete_memory), methods=["DELETE"]),
        Route("/api/v1/memories/{memory_id}/history", guarded(memory_history), methods=["GET"]),
        Route("/api/v1/memories/{memory_id}/distill", guarded(distill_memory), methods=["POST"]),
        Route("/api/v1/categories", guarded(list_categories_route), methods=["GET"]),
        Route("/api/v1/map", guarded(knowledge_map_route), methods=["GET"]),
        Route("/api/v1/tags/edit", guarded(edit_tags_route), methods=["POST"]),
        Route("/api/v1/maintenance", guarded(maintenance_status_route), methods=["GET"]),
        Route("/api/v1/maintenance/consolidate", guarded(consolidate_route), methods=["POST"]),
        Route("/api/v1/maintenance/toggle", guarded(maintenance_toggle_route), methods=["POST"]),
        Route("/api/v1/maintenance/entity-review", guarded(entity_review_route), methods=["POST"]),
        Route("/api/v1/maintenance/count", guarded(maintenance_count_route), methods=["GET"]),
        Route("/api/v1/maintenance/pause", guarded(maintenance_pause_route), methods=["POST"]),
        Route("/api/v1/maintenance/run/{key}", guarded(maintenance_run_route), methods=["POST"]),
        Route("/api/v1/maintenance/decide", guarded(maintenance_decide_route), methods=["POST"]),
        Route("/api/v1/maintenance/durability", guarded(durability_route), methods=["POST"]),
        Route("/api/v1/entities/remove", guarded(remove_entities_route), methods=["POST"]),
        # before /{entity_id}, or "retired" is read as an id
        Route("/api/v1/entities/retired", guarded(retired_entities_route), methods=["GET"]),
        Route("/api/v1/entities/restore", guarded(restore_entities_route), methods=["POST"]),
        Route("/api/v1/entities/merges", guarded(merges_route), methods=["GET"]),
        Route("/api/v1/entities/unmerge", guarded(unmerge_route), methods=["POST"]),
        Route("/api/v1/relations", guarded(relations_route), methods=["GET"]),
        Route("/api/v1/relations/backfill", guarded(backfill_relations_route), methods=["POST"]),
        Route("/api/v1/entities/backfill-types", guarded(backfill_entity_types_route), methods=["POST"]),
        Route("/api/v1/memories/repair-dates", guarded(repair_dates_route), methods=["POST"]),
        Route("/api/v1/memories/restore-context", guarded(restore_context_route), methods=["POST"]),
        Route("/api/v1/memories/split", guarded(split_memories_route), methods=["POST"]),
        Route("/api/v1/export", guarded(export_memories_route), methods=["GET"]),
        Route("/api/v1/import", guarded(import_memories_route), methods=["POST"]),
        Route("/api/v1/search", guarded(search), methods=["POST"]),
        Route("/api/v1/context", guarded(context), methods=["POST"]),
        Route("/api/v1/stats", guarded(stats), methods=["GET"]),
        Route("/api/v1/about", guarded(about), methods=["GET"]),
        Route("/api/v1/entities", guarded(list_entities), methods=["GET"]),
        Route("/api/v1/entities/merge", guarded(merge_entities_route), methods=["POST"]),
        Route("/api/v1/entities/proposals", guarded(list_proposals), methods=["GET"]),
        Route(
            "/api/v1/entities/proposals/{proposal_id}/confirm",
            guarded(confirm_proposal), methods=["POST"],
        ),
        Route(
            "/api/v1/entities/proposals/{proposal_id}/reject",
            guarded(reject_proposal), methods=["POST"],
        ),
        Route("/api/v1/entities/resolve", guarded(resolve_entities_route), methods=["POST"]),
        Route(
            "/api/v1/entities/{entity_id}/aliases",
            guarded(add_entity_alias),
            methods=["POST"],
        ),
        Route("/api/v1/entities/{entity_id}", guarded(rename_entity_route), methods=["PATCH"]),
        Route("/api/v1/entities/{entity_id}", guarded(get_entity), methods=["GET"]),
    ]
    if oauth is not None:
        # These MUST live at the domain root. FastMCP would add them inside its
        # own app, which is mounted at /mcp, putting the metadata documents at
        # /mcp/.well-known/... where no client looks for them.
        routes += create_auth_routes(
            provider=oauth,
            issuer_url=AnyHttpUrl(public_url),
            client_registration_options=ClientRegistrationOptions(
                enabled=True,
                valid_scopes=[MEMRY_SCOPE],
                default_scopes=[MEMRY_SCOPE],
            ),
            revocation_options=RevocationOptions(enabled=True),
        )
        # Two documents, one per URL a client may have been given: /mcp, and
        # the bare site URL that connector UIs invite people to paste. RFC 9728
        # keys the document by the resource's path, and a client that asked for
        # one URL will not read the other's document.
        for resource in (f"{public_url}/mcp", public_url):
            routes += create_protected_resource_routes(
                resource_url=AnyHttpUrl(resource),
                authorization_servers=[AnyHttpUrl(public_url)],
                scopes_supported=[MEMRY_SCOPE],
                resource_name="Memry",
            )
        routes += [
            Route("/oauth/login", oauth_login_form, methods=["GET"]),
            Route("/oauth/login", oauth_login_submit, methods=["POST"]),
        ]
    routes.append(Mount("/mcp", app=guarded_mcp_app))
    return Starlette(
        routes=routes, lifespan=lifespan, middleware=[
            Middleware(ResponseTimeMiddleware, window=response_window),
            Middleware(_NormalizeMcpPath),
        ],
    )


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_open_mode(store: MemoryStore, accounts: AccountStore) -> bool:
    """True when every request would be treated as admin (no key, tenants or accounts)."""
    return not store.config.api_key and not store.config.tenants and accounts.is_empty()


def check_bind_safety(store: MemoryStore, accounts: AccountStore, host: str) -> None:
    """Refuse to expose an unauthenticated server beyond loopback.

    resolve_principal() grants ADMIN to everyone in open mode, which is fine on
    127.0.0.1 and a public read/write memory store on 0.0.0.0. Setting
    MEMRY_API_KEY (or creating an account) is the fix; MEMRY_ALLOW_OPEN=1 is
    the explicit escape hatch for a port that a private network or a
    reverse proxy really does protect.
    """
    if not is_open_mode(store, accounts):
        return
    log = logging.getLogger("memry")
    if host in _LOOPBACK_HOSTS:
        log.warning(
            "no MEMRY_API_KEY, tenants or accounts configured: serving WITHOUT "
            "authentication on %s (loopback only)", host,
        )
        return
    if os.environ.get("MEMRY_ALLOW_OPEN") == "1":
        log.warning(
            "MEMRY_ALLOW_OPEN=1: serving WITHOUT authentication on %s. Anyone who "
            "can reach this port can read and write every memory.", host,
        )
        return
    lines = [
        f"memry serve: refusing to bind {host} without authentication - anyone "
        "who could reach this port would be able to read and write every memory.",
        "Fix one of:",
        "  - set MEMRY_API_KEY=<secret> (bearer token for REST and MCP), or",
        "  - create an account: memry account add <name> --password ..., or",
        "  - bind loopback only: memry serve --host 127.0.0.1, or",
        "  - set MEMRY_ALLOW_OPEN=1 if a private network or reverse proxy really "
        "protects this port.",
    ]
    raise SystemExit("\n".join(lines))


def main(host: str = "127.0.0.1", port: int = 8787) -> None:
    import uvicorn

    config = Config.load()
    require_models(config)
    store = MemoryStore(config)
    accounts = AccountStore(
        store.config.auth_db_path or default_auth_db_path(store.config.db_path)
    )
    check_bind_safety(store, accounts, host)

    # Behind a TLS-terminating proxy (the bundled Caddy), uvicorn must trust
    # X-Forwarded-Proto or it builds redirects as http:// - e.g. /mcp -> /mcp/.
    # Clients drop the Authorization header on such cross-scheme redirects and
    # then see a 401. Only the proxy can reach this port, so trust any peer.
    uvicorn.run(
        create_app(store, accounts=accounts),
        host=host,
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
