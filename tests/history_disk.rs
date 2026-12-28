use distill::{Form, History, Part, Role, Turn};
#[test]
fn store_reopen_forget_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let mut m = History::open(dir.path()).unwrap();
    let turns: Vec<_> = [
        ("one", "a very distinctive forgotten marker"),
        ("two", "a retained message"),
    ]
    .into_iter()
    .map(|(id, text)| Turn {
        id: id.into(),
        session: "s".into(),
        role: Role::User,
        at_ms: 1,
        parts: vec![Part {
            form: Form::Said,
            text: text.into(),
        }],
    })
    .collect();
    let mut embed = |texts: &[&str]| vec![vec![0.1; 384]; texts.len()];
    assert_eq!(m.store(&turns, &mut embed).unwrap(), 2);
    drop(m);
    let mut m = History::open(dir.path()).unwrap();
    assert_eq!(m.len(), 2);
    assert_eq!(m.forget(&["one".into()]).unwrap(), 1);
    drop(m);
    let mut m = History::open(dir.path()).unwrap();
    assert_eq!(m.len(), 1);
    assert_eq!(m.store(&turns, &mut embed).unwrap(), 0);
    for file in std::fs::read_dir(dir.path()).unwrap() {
        let bytes = std::fs::read(file.unwrap().path()).unwrap();
        assert!(!bytes
            .windows(b"distinctive forgotten marker".len())
            .any(|w| w == b"distinctive forgotten marker"));
    }
}
