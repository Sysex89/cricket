use crate::job::{Job, Status};
use crate::queue::MAX_ATTEMPTS;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: usize,
    pub running: usize,
    /// Failed, will be tried again.
    pub retrying: usize,
    /// Failed for good.
    pub failed: usize,
    pub done: usize,
}

pub fn count(jobs: &[Job]) -> Counts {
    let mut counts = Counts::default();
    for job in jobs {
        match job.status {
            Status::Queued => counts.queued += 1,
            Status::Running { .. } => counts.running += 1,
            Status::Failed { attempts, .. } if attempts < MAX_ATTEMPTS => counts.retrying += 1,
            Status::Failed { .. } => counts.failed += 1,
            Status::Done => counts.done += 1,
        }
    }
    counts
}
