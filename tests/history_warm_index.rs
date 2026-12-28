use distill::{Form, History, Part, Role, Search, Turn};

fn embed(texts: &[&str]) -> Vec<Vec<f32>> {
    texts
        .iter()
        .map(|_| {
            let mut v = vec![0.0; 384];
            v[0] = 1.0;
            v
        })
        .collect()
}

fn turn(n: usize) -> Turn {
    Turn {
        id: format!("{n}"),
        session: format!("s{}", n / 20),
        role: Role::User,
        at_ms: n as i64,
        parts: vec![Part {
            form: Form::Said,
            text: format!(
                "Topic{} the project discusses garden weather schedule reference item {n}",
                n % 17
            ),
        }],
    }
}

fn ask() -> Search<'static> {
    Search {
        query: "topic3 garden schedule",
        since_ms: None,
        until_ms: None,
        except: None,
        hits: 8,
        room: 4000,
    }
}

/// Reopened searches a folder afresh, as one History at a time has it open.
fn reopened(memory: History, dir: &std::path::Path) -> (History, Vec<distill::Found>) {
    drop(memory);
    let mut memory = History::open(dir).unwrap();
    let found = memory.search(&ask(), &mut embed, None).unwrap();
    (memory, found)
}

#[test]
fn incremental_index_matches_rebuild_and_forgetting() {
    let dir = tempfile::tempdir().unwrap();
    let mut memory = History::open(dir.path()).unwrap();
    memory
        .store(&(0..20).map(turn).collect::<Vec<_>>(), &mut embed)
        .unwrap();
    memory.search(&ask(), &mut embed, None).unwrap();
    memory
        .store(&(20..40).map(turn).collect::<Vec<_>>(), &mut embed)
        .unwrap();
    let warm = memory.search(&ask(), &mut embed, None).unwrap();
    let (mut memory, cold) = reopened(memory, dir.path());
    assert_eq!(warm, cold);
    memory.search(&ask(), &mut embed, None).unwrap();
    assert_eq!(memory.forget(&["3".into(), "20".into()]).unwrap(), 2);
    let after_forget = memory.search(&ask(), &mut embed, None).unwrap();
    let (_, cold) = reopened(memory, dir.path());
    assert_eq!(after_forget, cold);
}

#[test]
fn failed_append_leaves_warm_index_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("memory");
    let backup = dir.path().join("backup");
    let mut memory = History::open(&path).unwrap();
    memory.store(&[turn(3)], &mut embed).unwrap();
    let before = memory.search(&ask(), &mut embed, None).unwrap();
    std::fs::rename(&path, &backup).unwrap();
    assert!(memory.store(&[turn(20)], &mut embed).is_err());
    assert_eq!(before, memory.search(&ask(), &mut embed, None).unwrap());
    std::fs::rename(&backup, &path).unwrap();
    memory.store(&[turn(20)], &mut embed).unwrap();
    let warm = memory.search(&ask(), &mut embed, None).unwrap();
    let (_, cold) = reopened(memory, &path);
    assert_eq!(warm, cold);
}

#[test]
#[ignore = "manual synthetic timing"]
fn repeated_store_search_timing() {
    let dir = tempfile::tempdir().unwrap();
    let mut memory = History::open(dir.path()).unwrap();
    let mut store = std::time::Duration::ZERO;
    let mut search = std::time::Duration::ZERO;
    for batch in 0..80 {
        let rows: Vec<_> = (batch * 50..(batch + 1) * 50).map(turn).collect();
        let started = std::time::Instant::now();
        memory.store(&rows, &mut embed).unwrap();
        store += started.elapsed();
        let started = std::time::Instant::now();
        assert!(!memory.search(&ask(), &mut embed, None).unwrap().is_empty());
        search += started.elapsed();
    }
    eprintln!(
        "80 batches, 4000 turns: store {store:?}, search {search:?}, total {:?}",
        store + search
    );
}
