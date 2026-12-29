use jobqueue::queue::{Queue, QueueError};
use jobqueue::{codec, render, stats};

#[test]
fn jobs_run_in_order() {
    let mut queue = Queue::new();
    let (a, b) = (queue.push("a"), queue.push("b"));
    assert_eq!(queue.next(), Some(a));
    assert_eq!(queue.next(), Some(b));
    assert_eq!(queue.next(), None);
    assert_eq!(queue.finish(a), Ok(()));
    assert_eq!(queue.finish(a), Err(QueueError::NotRunning(a)));
    assert_eq!(queue.finish(99), Err(QueueError::Unknown(99)));
}

#[test]
fn todays_files_survive_a_round_trip() {
    let text = "1|done|a\\pb\n2|running|two\\nlines\n3|queued|back\\\\slash\n";
    let jobs = codec::decode(text).unwrap();
    assert_eq!(jobs[0].payload, "a|b");
    assert_eq!(codec::encode(&jobs), text);
    assert_eq!(stats::count(&jobs).running, 1);
    assert_eq!(render::table(&jobs).lines().nth(1), Some("   2  running  two lines"));
}
