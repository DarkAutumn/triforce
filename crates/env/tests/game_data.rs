//! `GameData` load errors users see when configs, game.yaml tags and routes.yaml disagree, and specialist
//! lookup by name or path.  Each case edits a temporary copy of the repo's data.

mod common;

use env::GameData;
use std::path::Path;

/// A copy of the game data (`triforce/game.yaml`, `triforce/routes.yaml`, `triforce/heart_value.json`,
/// `triforce/chain_hp.json`, `specialists/`) under a temp dir.
fn copy_data() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    let repo = common::repo();
    // Its own (empty) harvested folder: else `paths::data_dir` reads the store's harvested snapshot, whose route
    // namespaces would ask these trimmed tables for their own.
    std::fs::create_dir_all(tmp.path().join("triforce/states/harvested")).unwrap();
    std::fs::create_dir_all(tmp.path().join("specialists")).unwrap();
    for rel in ["triforce/game.yaml", "triforce/routes.yaml", "triforce/heart_value.json", "triforce/chain_hp.json"] {
        std::fs::copy(repo.join(rel), tmp.path().join(rel)).unwrap();
    }
    for entry in std::fs::read_dir(repo.join("specialists")).unwrap() {
        let path = entry.unwrap().path();
        // The families are the top-level YAML files.
        if path.extension().is_none_or(|e| e != "yaml") {
            continue;
        }
        std::fs::copy(
            &path,
            tmp.path()
                .join("specialists")
                .join(path.file_name().unwrap()),
        )
        .unwrap();
    }
    // And `hundred`'s own tasks: they list the rooms only that route tags (2:0x4f, 2:0x3f), which the families'
    // files leave to them (`GameData::cross_check`); and `d3first`'s, which each of those extends.
    for route in ["hundred", "d3first"] {
        let own = tmp.path().join("specialists").join(route);
        std::fs::create_dir_all(&own).unwrap();
        for entry in std::fs::read_dir(repo.join("specialists").join(route)).unwrap() {
            let path = entry.unwrap().path();
            std::fs::copy(&path, own.join(path.file_name().unwrap())).unwrap();
        }
    }
    tmp
}

fn edit(root: &Path, rel: &str, from: &str, to: &str) {
    let path = root.join(rel);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(from), "{rel} lacks {from:?}");
    std::fs::write(&path, text.replacen(from, to, 1)).unwrap();
}

fn load_error(root: &Path) -> String {
    GameData::load(root).unwrap_err().to_string()
}

#[test]
fn an_unmodified_copy_loads() {
    let tmp = copy_data();
    let data = GameData::load(tmp.path()).unwrap();
    assert!(data.chain_hp.contains_key("9:0x10"), "the shipped profile (round 29's level 9) loads");
    assert_eq!(data.states_dir, tmp.path().join("triforce/states"));
}

/// Round 26: a heart-value table fitted for the route before it changed (here: another exit at one step) does not
/// stop the data from loading (the fitter reads the route through it to refit), but a family that prices hearts by
/// it is refused when it is handed out; a family that reads no table is not.
#[test]
fn a_stale_heart_value_table_stops_only_the_families_that_read_it() {
    let tmp = copy_data();
    edit(tmp.path(), "triforce/heart_value.json", "\"exit\": \"triforce\"", "\"exit\": \"N\"");
    let data = GameData::load(tmp.path()).unwrap();
    let error = data.specialist("goriya").unwrap_err().to_string();
    assert!(error.contains("does not match route") && error.contains("refit"), "{error}");
    assert!(!data.specialists["ow-start"].reward.heart_value.uses_table());
    data.specialist("ow-start").unwrap();
}

/// Phase X: a route's start states are built before its chains can fit its tables, so a family holding states in a
/// route's namespace (here like-like's `d3first_4_32w_0`, with `chain_hp` and `heart_value` but no
/// `chain_hp.d3first.json` or `heart_value.d3first.json`) still loads and is handed out (the state builder, the
/// runner, d2first's chains); only an env that draws its start states (`check_draws`) asks for the namespace's tables.
#[test]
fn a_routes_states_without_their_tables_stop_only_the_draws() {
    let tmp = copy_data();
    let states = tmp.path().join("triforce/states");
    std::fs::create_dir_all(&states).unwrap();
    std::fs::copy(common::repo().join("triforce/states/4_32w_0.state"), states.join("d3first_4_32w_0.state")).unwrap();
    let data = GameData::load(tmp.path()).unwrap();
    let like_like = data.specialist("like-like").unwrap();
    data.check_config(&like_like).unwrap();
    let error = data.check_draws(&like_like).unwrap_err().to_string();
    assert!(error.contains("chain_hp.d3first.json"), "{error}");
    std::fs::remove_file(states.join("d3first_4_32w_0.state")).unwrap();
    let data = GameData::load(tmp.path()).unwrap();
    data.check_draws(&data.specialist("like-like").unwrap()).unwrap();
}

/// Round 27: a table prices its own route and the routes it extends (V at a step depends only on the steps up to the
/// next triforce).  With a scouting route `{extends: d2first, steps: [...]}` beside it (as `d6` was before it merged),
/// `d2first`'s table prices `d2first` only: a family on the scouting route is refused and an episode there gets no
/// table (the plain health terms).  Fitted on the scouting route, it prices both.  Since 1.9.0.0 `d2first` ends the
/// game (`exit: end`, which nothing may follow), so the scouting route here takes `d2first`'s last step, Zelda's
/// room, and `d2first`'s table its row.
#[test]
fn a_table_prices_the_routes_its_own_extends() {
    let tmp = copy_data();
    let end = "- {level: 9, room: '0x32', specialist: ganon, entry: S, exit: end, clear: true}\n";
    edit(tmp.path(), "triforce/routes.yaml", end, "");
    let scout = format!("\nscout:\n  extends: d2first\n  steps:\n  {end}clips-gauntlet:\n");
    edit(tmp.path(), "triforce/routes.yaml", "\nclips-gauntlet:\n", &scout);
    let path = tmp.path().join("triforce/heart_value.json");
    let mut table: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let last = table["steps"].as_array_mut().unwrap().pop().unwrap();
    assert_eq!((last["room"].as_str(), last["exit"].as_str()), (Some("9:0x32"), Some("end")));
    std::fs::write(&path, serde_json::to_string(&table).unwrap()).unwrap();
    let data = GameData::load(tmp.path()).unwrap();
    assert_eq!(data.heart_values.as_deref().unwrap().routes, ["d2first"]);
    let goriya = data.specialist("goriya").unwrap();
    assert!(data.heart_values_for(&goriya, "d2first").is_some() && data.heart_values_for(&goriya, "scout").is_none());
    let mut on_scout = (*goriya).clone();
    on_scout.route = Some("scout".into());
    let error = data.check_heart_values(&on_scout).unwrap_err().to_string();
    assert!(error.contains("neither is nor extends"), "{error}");
    // The table fitted on the scouting route: d2first's rows and one more.
    assert_eq!(last["step"], data.map.routes["d2first"].len());
    table["route"] = "scout".into();
    table["steps"].as_array_mut().unwrap().push(last);
    std::fs::write(&path, serde_json::to_string(&table).unwrap()).unwrap();
    let data = GameData::load(tmp.path()).unwrap();
    assert_eq!(data.heart_values.as_deref().unwrap().routes, ["d2first", "scout"]);
    assert!(data.heart_values_for(&goriya, "d2first").is_some() && data.heart_values_for(&goriya, "scout").is_some());
    data.check_heart_values(&on_scout).unwrap();
}

#[test]
fn a_family_without_a_config_is_rejected() {
    let tmp = copy_data();
    std::fs::remove_file(tmp.path().join("specialists/wallmaster.yaml")).unwrap();
    let err = load_error(tmp.path());
    assert!(err.starts_with("routes.yaml: families: ["), "{err}");
    assert!(err.contains("!= specialists/*.yaml"), "{err}");
}

#[test]
fn a_config_must_declare_its_file_name() {
    let tmp = copy_data();
    edit(
        tmp.path(),
        "specialists/boss-aquamentus.yaml",
        "name: boss-aquamentus",
        "name: aqua",
    );
    assert_eq!(
        load_error(tmp.path()),
        "specialists/boss-aquamentus.yaml: name: declares name \"aqua\""
    );
}

#[test]
fn config_rooms_must_match_the_game_yaml_tags() {
    let tmp = copy_data();
    edit(
        tmp.path(),
        "specialists/boss-aquamentus.yaml",
        "rooms: ['(1, 0x35)', '(7, 0x2a)']",
        "rooms: ['(1, 0x35)', '(7, 0x2a)', '(1, 0x36)']",
    );
    assert_eq!(
        load_error(tmp.path()),
        "specialists/boss-aquamentus.yaml: rooms: [(1, 0x35), (1, 0x36), (7, 0x2a)] != game.yaml rooms tagged \
         `specialist: boss-aquamentus` [(1, 0x35), (7, 0x2a)]"
    );
}

/// A room only one route tags is its own task's to list (`specialists/<route>/<family>.yaml`, `hundred`'s 2:0x4f
/// and 2:0x3f), so the families' files never change for it. A copy of the data without that task (the families'
/// files alone), or a task that leaves the room out, is refused, and the refusal names the room, the route and the
/// file it belongs in.
#[test]
fn a_room_only_one_route_tags_belongs_in_that_routes_own_task() {
    let tmp = copy_data();
    std::fs::remove_file(tmp.path().join("specialists/hundred/goriya.yaml")).unwrap();
    let e = load_error(tmp.path());
    assert!(e.starts_with("specialists/goriya.yaml: rooms: ["), "{e}");
    assert!(
        e.ends_with(
            "; (2, 0x4f) is tagged only in hundred's own game.yaml rooms: it belongs in that route's own task, \
             specialists/hundred/goriya.yaml (the family's rooms and this one), which is missing"
        ),
        "{e}"
    );
    let tmp = copy_data();
    edit(tmp.path(), "specialists/hundred/trap-room.yaml", ", '(2, 0x3f)'", "");
    let e = load_error(tmp.path());
    assert!(e.contains("(2, 0x3f) is tagged only in hundred's own game.yaml rooms"), "{e}");
    assert!(e.ends_with("specialists/hundred/trap-room.yaml (the family's rooms and this one), which does not list it"), "{e}");
}

#[test]
fn bad_config_values_name_the_file_and_key() {
    let tmp = copy_data();
    edit(
        tmp.path(),
        "specialists/boss-aquamentus.yaml",
        "max_steps: 400",
        "max_steps: 0",
    );
    let err = load_error(tmp.path());
    assert!(
        err.starts_with("specialists/boss-aquamentus.yaml: max_steps:"),
        "{err}"
    );
}

#[test]
fn specialists_resolve_by_name_or_yaml_path() {
    let data = common::game_data();
    assert_eq!(data.specialist("goriya").unwrap().name, "goriya");
    let err = data.specialist("nope").unwrap_err().to_string();
    assert!(
        err.starts_with("No specialist config specialists/nope.yaml; known: ["),
        "{err}"
    );
    assert!(err.contains("\"goriya\""), "{err}");

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("custom.yaml");
    std::fs::write(
        &path,
        "name: custom\nrooms: ['(1, 0x44)']\nsuccess: [exit-correct]\n",
    )
    .unwrap();
    let custom = data.specialist(path.to_str().unwrap()).unwrap();
    assert_eq!(custom.name, "custom");
    // A path config is validated against the map like any other.
    std::fs::write(
        &path,
        "name: custom\nrooms: ['(1, 0x44)']\nsuccess: [exit-correct]\nroute: nowhere\n",
    )
    .unwrap();
    let err = data
        .specialist(path.to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(err.contains("route: unknown route \"nowhere\""), "{err}");
    // A missing .yaml path is an unknown specialist, not an I/O error.
    let missing = tmp.path().join("missing.yaml");
    let err = data
        .specialist(missing.to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(err.starts_with("No specialist config"), "{err}");
}

/// The shipped table of the old format (hearts by room) as one keyed by door (format 2): each room's hearts under
/// its door from S (a cave's under its interior) with no bombs, fitted from `model`, plus `doors`.
fn door_table(root: &Path, model: &str, doors: serde_json::Value) {
    let path = root.join("triforce/chain_hp.json");
    let rooms: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let mut table = serde_json::Map::new();
    for (room, hearts) in rooms {
        let mut parts = room.split(':');
        let (level, value, cave) = (parts.next().unwrap(), &parts.next().unwrap()[2..], parts.next().is_some());
        let door = format!("{level}_{value}{}", if cave { "cave" } else { "s" });
        let bombs = vec![0; hearts.as_array().unwrap().len()];
        table.insert(door, serde_json::json!({"hearts": hearts, "bombs": bombs}));
    }
    table.extend(doors.as_object().unwrap().clone());
    let file = serde_json::json!({"format": 2, "provenance": {"model": model}, "doors": table});
    std::fs::write(path, serde_json::to_string(&file).unwrap()).unwrap();
}

/// 2.0.3.0 (the owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default"): a
/// fitted table keyed by door gives a room entered from two sides an entry a side, each arrival's bombs beside its
/// hearts; `chain_bombs` needs such a table, and a task that names the model its arrivals come from draws only from a
/// table fitted from that model: before the refit (the old format) nothing from the table, the `hp` and `bombs`
/// draws standing; a table of another model refuses it.
#[test]
fn a_table_keyed_by_door_serves_each_door_and_says_what_it_was_fitted_from() {
    use env::start_states::Arrivals;
    let patra_room = zelda::MapLocation::new(9, 0x27, false);
    // The shipped table (hearts by room): one profile for both doors, no bombs, no model named.
    let tmp = copy_data();
    let old = GameData::load(tmp.path()).unwrap();
    let patra = old.specialist("patra").unwrap();
    assert!(old.arrivals(None, "9_27w_0", patra_room, None) == old.arrivals(None, "9_27n_0", patra_room, None));
    assert!(old.arrivals(None, "9_27w_0", patra_room, None).is_some_and(|a| a.bombs.is_none()));
    let mut with_bombs = (*patra).clone();
    with_bombs.ram_randomization.chain_bombs = Some(0.5);
    let error = old.check_chain_hp(&with_bombs).unwrap_err().to_string();
    assert!(error.contains("chain_bombs") && error.contains("old format") && error.contains("--model"), "{error}");
    old.check_chain_hp(&patra).unwrap();
    // Before the refit a task naming 2.0.2.0 loads and draws nothing from the old table, its bombs share included.
    let mut named = (*patra).clone();
    named.arrivals_from = Some("2.0.2.0".into());
    old.check_chain_hp(&named).unwrap();
    let mut named_bombs = with_bombs.clone();
    named_bombs.arrivals_from = Some("2.0.2.0".into());
    old.check_chain_hp(&named_bombs).unwrap();
    assert!(old.arrivals(None, "9_27w_0", patra_room, Some("2.0.2.0")).is_none());

    let doors = serde_json::json!({
        "9_27w": {"hearts": [1.0, 1.5, 2.0, 2.5, 3.0], "bombs": [0, 1, 2, 3, 4]},
        "9_27n": {"hearts": [9.0, 9.0, 9.0, 9.0, 9.0, 9.0], "bombs": [8, 8, 8, 8, 8, 8]},
    });
    door_table(tmp.path(), "2.0.2.0", doors);
    let data = GameData::load(tmp.path()).unwrap();
    assert!(data.chain_hp.is_empty() && data.arrival_tables[""].model.as_deref() == Some("2.0.2.0"));
    let west = data.arrivals(None, "9_27w_0", patra_room, None).unwrap();
    assert_eq!(west, Arrivals { hearts: &[1.0, 1.5, 2.0, 2.5, 3.0], bombs: Some(&[0, 1, 2, 3, 4]) });
    assert_eq!(data.arrivals(None, "9_27w_0", patra_room, Some("2.0.2.0")), Some(west), "the refit: drawn at once");
    assert_eq!(data.arrivals(None, "9_27n_0", patra_room, None).unwrap().hearts.len(), 6);
    assert!(data.arrivals(None, "9_27e_0", patra_room, None).is_none(), "a door the table lacks keeps the `hp` draw");
    assert!(data.arrivals(None, "start", patra_room, None).is_none());
    assert!(data.arrivals(None, "9_27w_v2_0", patra_room, None).is_none());
    data.check_chain_hp(&with_bombs).unwrap();
    data.check_chain_hp(&named).unwrap();
    data.check_chain_hp(&named_bombs).unwrap();
    named.arrivals_from = Some("2.0.3.1".into());
    let error = data.check_chain_hp(&named).unwrap_err().to_string();
    assert!(error.contains("\"2.0.3.1\"") && error.contains("was fitted from \"2.0.2.0\""), "{error}");
    assert!(data.arrivals(None, "9_27w_0", patra_room, Some("2.0.3.1")).is_none());
    // A table keyed by door that does not say what it was fitted from is refused by a task that names a model.
    let path = tmp.path().join("triforce/chain_hp.json");
    let mut file: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    file["provenance"] = serde_json::json!({});
    std::fs::write(&path, file.to_string()).unwrap();
    let unsaid = GameData::load(tmp.path()).unwrap();
    named.arrivals_from = Some("2.0.2.0".into());
    let error = unsaid.check_chain_hp(&named).unwrap_err().to_string();
    assert!(error.contains("2.0.2.0") && error.contains("does not say what it was fitted from"), "{error}");
    unsaid.check_chain_hp(&patra).unwrap();

    // A table that is not one: another format, a key that is no door, hearts without their bombs.
    for (doors, format, why) in [
        (serde_json::json!({}), 3, "format 3"),
        (serde_json::json!({"9:0x27": {"hearts": [1.0], "bombs": [0]}}), 2, "is no door"),
        (serde_json::json!({"9_27w_0": {"hearts": [1.0], "bombs": [0]}}), 2, "is no door"),
        (serde_json::json!({"9_27w": {"hearts": [1.0, 2.0], "bombs": [0]}}), 2, "one of each an arrival"),
    ] {
        let file = serde_json::json!({"format": format, "provenance": {}, "doors": doors});
        std::fs::write(tmp.path().join("triforce/chain_hp.json"), file.to_string()).unwrap();
        let error = load_error(tmp.path());
        assert!(error.contains("triforce/chain_hp.json") && error.contains(why), "{why}: {error}");
    }
}
