use crate::job::{Job, Status};

/// One line per job: id, status, payload.
pub fn table(jobs: &[Job]) -> String {
    jobs.iter()
        .map(|job| format!("{:>4}  {}  {}\n", job.id, label(job.status), job.payload.replace('\n', " ")))
        .collect()
}

fn label(status: Status) -> &'static str {
    match status {
        Status::Queued => "queued",
        Status::Running => "running",
        Status::Done => "done",
    }
}
