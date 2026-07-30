# MRS benchmark models (`eve-py/experiments/`)

These are the input games for *Minimal Rational Synthesis* (MRS). Every model is
an SRML/RML **reactive-module game**: a list of `module` blocks, each declaring the
variables it controls, its `init` and `update` guarded commands (`guard ~> assignment`),
and its temporal `goal`; a final `property` block holds the queried specification
(the E-Nash / Cooperative-Rational-Synthesis objective). Comments run from `--` to the
end of the line.

Every `.rml` file in this tree carries a header comment describing the scenario, the
arena, each player's goal, the queried specification, and what that instance is meant
to test. Read the header first; this file is only the index.

## The three fragment cases

The pair in the `CASE` field of each header names the fragment of the player goals
first and the fragment of the *queried specification* second.

| Case | Player goals | Query | Why it matters |
|---|---|---|---|
| `LTL-LTL` | LTL | LTL | Punishment goes through parity games over LTL automata; MRS-Out is 2EXPTIME-complete. Exact witness search is a shortest Büchi-lasso search. |
| `GR(1)-LTL` | GR(1) | LTL | Native recurrence monitors for the players, LTL determinisation only for the query; MRS-D is PSPACE-complete. Exact search is a fair-lasso search with obligation masks. |
| `GR(1)-GR(1)` | GR(1) | GR(1) | Fully native, no LTL automata at all — but the shortest lasso must cover several recurrence obligations, which makes MRS-D NP-complete. Exact search is an RC2 OPT-MaxSAT call. |

Note that the case recorded for a run is decided by the *shape* of the stored formulas,
not by the file name. A query such as `(G F s1) and (G F s2)` is a conjunction of
recurrences rather than a GR(1) implication, so it is handled as an LTL query even
where the file is named `..._gr1_gr1_...`. The affected files say so in their headers.

## Scaling suites

Four generated suites back the scaling figure. Each contains 20 instances (19 for
`gossip_scaling`, which starts at two servers) in each of the three cases.

| Directory | Axis | Fixed | Growing |
|---|---|---|---|
| `client_server_scaling/` | agents | formula shape | one request player per step (arena is exponential in agents) |
| `gossip_scaling/` | agents | formula shape | one server module per step (no environment module: the arena *is* the product of the players) |
| `client_server_formula_scaling/` | property terms | arena (5 states / 20 transitions) | one conjunct appended to the query per step |
| `gossip_formula_scaling/` | property terms | arena (8 states / 27 transitions) | one conjunct appended to the query per step |

## Stand-alone models


### Classical and synthetic benchmarks

| File | Paper name (agents) | Case |
|---|---|---|
| `bisim_ne1.rml` | bisim-ne1 (3) | LTL-LTL |
| `bisim_ne2.rml` | bisim-ne2 (3) | LTL-LTL |
| `bisim_ne3.rml` | bisim-ne3 (3) | LTL-LTL |
| `bisim_ne4.rml` | bisim-ne4 (3) | LTL-LTL |
| `bisim_ne5.rml` | bisim-ne5 (3) | LTL-LTL |
| `bisim_ne6.rml` | bisim-ne6 (3) | LTL-LTL |
| `bisim_ne7.rml` | bisim-ne7 (3) | LTL-LTL |
| `bisim_ne8.rml` | bisim-ne8 (3) | LTL-LTL |
| `client-server` | client-server (2) | LTL-LTL |
| `cop_2agent` | cop (2) | LTL-LTL |
| `cop_3agent` | cop (3) | LTL-LTL |
| `cop_5agent` | cop (5) | LTL-LTL |
| `gifford2.rml` | gifford2 (2) | LTL-LTL |
| `gifford3.rml` | gifford3 (3) | LTL-LTL |
| `gifford4.rml` | gifford4 (4) | LTL-LTL |
| `gifford5.rml` | gifford5 (5) | LTL-LTL |
| `gifford6.rml` | gifford6 (6) | LTL-LTL |
| `gifford7.rml` | gifford7 (7) | LTL-LTL |
| `gifford8.rml` | gifford8 (8) | LTL-LTL |
| `gossip` | gossip (3) | LTL-LTL |
| `gossip_protocol2.rml` | gossip-protocol2 (2) | LTL-LTL |
| `gossip_protocol3.rml` | gossip-protocol3 (3) | LTL-LTL |
| `gossip_protocol4.rml` | gossip-protocol4 (4) | LTL-LTL |
| `gossip_protocol5.rml` | gossip-protocol5 (5) | LTL-LTL |
| `gossip_protocol6.rml` | gossip-protocol6 (6) | LTL-LTL |
| `gossip_protocol7.rml` | gossip-protocol7 (7) | LTL-LTL |
| `matching_pennies` | matching-pennies (2) | LTL-LTL |
| `ring-based` | ring-based (4) | LTL-LTL |
| `client-server-gr1-goals-ltl-spec.rml` | client-server (2) | GR(1)-LTL |
| `client-server-gr1-goals-gr1-spec.rml` | client-server (2) | GR(1)-LTL |
| `cop_2agent_gr1_ltl.rml` | cop-2agent-gr1-ltl (2) | GR(1)-LTL |
| `cop_3agent_gr1_ltl.rml` | cop-3agent-gr1-ltl (3) | GR(1)-LTL |
| `lego_forklift_gr1.rml` | lego-forklift (1) | GR(1)-LTL |
| `matching_pennies_gr1_ltl.rml` | matching-pennies (2) | GR(1)-LTL |
| `mcts_gr1_automotive_cell.rml` | mcts-automotive-cell (2) | GR(1)-LTL |
| `warehouse_robots_gr1_ltl.rml` | warehouse-robots (3) | GR(1)-LTL |
| `data_center_gr1_gr1.rml` | data-centre (3) | GR(1)-GR(1) |
| `gossip-gr1-goals-gr1-spec.rml` | gossip (3) | GR(1)-GR(1) |
| `gossip_gr1_3_gr1.rml` | gossip-3-gr1 (3) | GR(1)-GR(1) |
| `gossip_gr1_5_gr1.rml` | gossip-5-gr1 (5) | GR(1)-GR(1) |
| `multi_drone_patrol_gr1_gr1.rml` | multi-drone-patrol (4) | GR(1)-GR(1) |
| `supply_chain_gr1_gr1.rml` | supply-chain (3) | GR(1)-GR(1) |
| `traffic_intersection_gr1_gr1.rml` | traffic-intersection (2) | GR(1)-GR(1) |


### Domain-labelled application models

| File | Paper name (agents) | Case |
|---|---|---|
| `ltl_ltl_large_fleet.rml` | large-fleet (5) | LTL-LTL |
| `ltl_ltl_small_warehouse.rml` | small-warehouse (2) | LTL-LTL |
| `data_center_gr1_ltl_complex.rml` | data-center (4) | GR(1)-LTL |
| `drone_delivery_gr1_ltl_simple.rml` | drone-delivery (4) | GR(1)-LTL |
| `hospital_triage_gr1_ltl_complex.rml` | hospital-triage (3) | GR(1)-LTL |
| `gr1_gr1_large_grid.rml` | large-grid (5) | GR(1)-LTL |
| `gr1_ltl_large_logistics.rml` | large-logistics (5) | GR(1)-LTL |
| `rail_crossing_gr1_ltl_complex.rml` | rail-crossing (2) | GR(1)-LTL |
| `gr1_gr1_small_clinic.rml` | small-clinic (2) | GR(1)-LTL |
| `gr1_ltl_small_dispatch.rml` | small-dispatch (2) | GR(1)-LTL |
| `traffic_lights_gr1_ltl_simple.rml` | traffic-lights (2) | GR(1)-LTL |
| `warehouse_robots_gr1_ltl_simple.rml` | warehouse-robots (3) | GR(1)-LTL |
| `airport_gates_gr1_gr1_complex.rml` | airport-gates (3) | GR(1)-GR(1) |
| `assembly_line_gr1_gr1_complex.rml` | assembly-line (4) | GR(1)-GR(1) |
| `elevator_bank_gr1_gr1_simple.rml` | elevator-bank (3) | GR(1)-GR(1) |
| `pipeline_inspection_gr1_gr1_simple.rml` | pipeline-inspection (5) | GR(1)-GR(1) |
| `smart_grid_gr1_gr1_simple.rml` | smart-grid (3) | GR(1)-GR(1) |
| `telecom_relay_gr1_gr1_complex.rml` | telecom-relay (4) | GR(1)-GR(1) |


### Cross-fragment stress tests

| File | Paper name (agents) | Case |
|---|---|---|
| `ltl_ltl_complex_n4.rml` | complex-n4 (4) | LTL-LTL |
| `ltl_ltl_n3.rml` | n3 (3) | LTL-LTL |
| `ltl_ltl_n5.rml` | n5 (5) | LTL-LTL |
| `ltl_ltl_n8.rml` | n8 (8) | LTL-LTL |
| `gr1_ltl_complex_n4.rml` | complex-n4 (4) | GR(1)-LTL |
| `gr1_ltl_n3.rml` | n3 (3) | GR(1)-LTL |
| `gr1_ltl_n5.rml` | n5 (5) | GR(1)-LTL |
| `gr1_ltl_n8.rml` | n8 (8) | GR(1)-LTL |
| `gr1_gr1_complex_n4.rml` | complex-n4 (4) | GR(1)-GR(1) |
| `gr1_gr1_n3.rml` | n3 (3) | GR(1)-GR(1) |
| `gr1_gr1_n5.rml` | n5 (5) | GR(1)-GR(1) |
| `gr1_gr1_n8.rml` | n8 (8) | GR(1)-GR(1) |


Seven of these files carry no `.rml` extension (`client-server`, `cop_2agent`,
`cop_3agent`, `cop_5agent`, `gossip`, `matching_pennies`, `ring-based`). They are
SRML models all the same and are read by the same parser.
