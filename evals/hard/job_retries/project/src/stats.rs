use crate::job::{Job, Status};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: usize,
    pub running: usize,
    pub done: usize,
}

pub fn count(jobs: &[Job]) -> Counts {
    let mut counts = Counts::default();
    for job in jobs {
        match job.status {
            Status::Queued => counts.queued += 1,
            Status::Running => counts.running += 1,
            Status::Done => counts.done += 1,
        }
    }
    counts
}
