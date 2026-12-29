use jobqueue::job::{Job, Status};
use jobqueue::queue::{Queue, QueueError, MAX_ATTEMPTS};
use jobqueue::{codec, render, stats};

fn reload(queue: &Queue) -> Queue {
    let text = codec::encode(queue.jobs());
    let jobs = codec::decode(&text).unwrap();
    assert_eq!(jobs, queue.jobs(), "{text}");
    Queue::from_jobs(jobs)
}

#[test]
fn three_attempts_and_no_more_across_reloads() {
    assert_eq!(MAX_ATTEMPTS, 3);
    let mut queue = Queue::new();
    let id = queue.push("a");
    for attempt in 1..=3 {
        queue = reload(&queue);
        assert_eq!(queue.next(), Some(id), "attempt {attempt}");
        assert_eq!(queue.jobs()[0].status, Status::Running { failed: attempt - 1 });
        queue = reload(&queue);
        assert_eq!(queue.fail(id, "no"), Ok(()));
        assert_eq!(queue.jobs()[0].status, Status::Failed { attempts: attempt, reason: "no".into() });
    }
    assert_eq!(reload(&queue).next(), None);
    assert_eq!(queue.fail(id, "again"), Err(QueueError::NotRunning(id)));
    assert_eq!(queue.finish(id), Err(QueueError::NotRunning(id)));
    assert_eq!(queue.fail(9, "x"), Err(QueueError::Unknown(9)));
}

#[test]
fn a_retry_can_finish() {
    let mut queue = Queue::new();
    let id = queue.push("a");
    queue.next();
    queue.fail(id, "no").unwrap();
    queue.next();
    assert_eq!(queue.finish(id), Ok(()));
    assert_eq!(queue.jobs()[0].status, Status::Done);
}

#[test]
fn queued_first_then_fewest_attempts_then_lowest_id() {
    let failed = |attempts| Status::Failed { attempts, reason: String::new() };
    let job = |id, status| Job { id, payload: String::new(), status };
    let mut queue = Queue::from_jobs(vec![
        job(6, Status::Queued), job(1, failed(2)), job(4, failed(1)), job(2, failed(3)), job(3, failed(1)),
    ]);
    let order: Vec<_> = std::iter::from_fn(|| queue.next()).collect();
    assert_eq!(order, [6, 3, 4, 1]);
}

#[test]
fn any_reason_survives() {
    for reason in ["", "a|b", "a:b:c", "two\nlines", "back\\slash", "\\p", "\\n", "::", "|", "caf\u{e9}"] {
        let jobs = vec![Job {
            id: 1, payload: reason.into(), status: Status::Failed { attempts: 2, reason: reason.into() },
        }];
        let text = codec::encode(&jobs);
        assert_eq!(text.lines().count(), 1, "{text:?}");
        assert_eq!(codec::decode(&text).unwrap(), jobs, "{text:?}");
    }
    let jobs = [Job { id: 1, payload: "p".into(), status: Status::Failed { attempts: 2, reason: "a:b|c".into() } }];
    assert_eq!(codec::encode(&jobs), "1|failed:2:a:b\\pc|p\n");
    let running = |failed| [Job { id: 1, payload: "p".into(), status: Status::Running { failed } }];
    assert_eq!(codec::encode(&running(0)), "1|running|p\n");
    assert_eq!(codec::encode(&running(2)), "1|running:2|p\n");
}

#[test]
fn bad_lines_are_errors() {
    for status in ["failed", "failed:1", "failed:0:x", "failed:4:x", "failed:x:y", "failed:-1:x", "failed:1:\\q",
                   "running:0", "running:3", "running:", "running:x", "Failed:1:x"] {
        assert!(codec::decode(&format!("1|{status}|p\n")).is_err(), "{status}");
    }
}

#[test]
fn counts_and_table() {
    let text = "1|failed:2:a\\nb|p\n2|failed:3:x|p\n3|running:1|p\n4|running|p\n5|queued|p\n6|done|p\n";
    let jobs = codec::decode(text).unwrap();
    let counts = stats::count(&jobs);
    assert_eq!((counts.retrying, counts.failed, counts.running, counts.queued, counts.done), (1, 1, 2, 1, 1));
    let table = render::table(&jobs);
    let rows: Vec<_> = table.lines().map(str::trim).collect();
    assert_eq!(rows[..4], ["1  failed 2/3: a b  p", "2  failed 3/3: x  p", "3  running (try 2/3)  p", "4  running  p"]);
}
