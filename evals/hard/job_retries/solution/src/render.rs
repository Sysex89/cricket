use crate::job::{Job, Status};
use crate::queue::MAX_ATTEMPTS;

/// One line per job: id, status, payload.
pub fn table(jobs: &[Job]) -> String {
    jobs.iter()
        .map(|job| format!("{:>4}  {}  {}\n", job.id, label(&job.status), job.payload.replace('\n', " ")))
        .collect()
}

fn label(status: &Status) -> String {
    match status {
        Status::Queued => "queued".into(),
        Status::Running { failed: 0 } => "running".into(),
        Status::Running { failed } => format!("running (try {}/{MAX_ATTEMPTS})", failed + 1),
        Status::Failed { attempts, reason } => {
            format!("failed {attempts}/{MAX_ATTEMPTS}: {}", reason.replace('\n', " "))
        }
        Status::Done => "done".into(),
    }
}
