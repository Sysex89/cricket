use crate::job::{Job, Status};

pub const MAX_ATTEMPTS: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueError {
    Unknown(u64),
    NotRunning(u64),
}

#[derive(Debug, Default)]
pub struct Queue {
    jobs: Vec<Job>,
}

impl Queue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take over jobs read from a file. Their order does not matter.
    pub fn from_jobs(mut jobs: Vec<Job>) -> Self {
        jobs.sort_by_key(|job| job.id);
        Self { jobs }
    }

    pub fn jobs(&self) -> &[Job] {
        &self.jobs
    }

    pub fn push(&mut self, payload: &str) -> u64 {
        let id = self.jobs.last().map_or(1, |job| job.id + 1);
        self.jobs.push(Job { id, payload: payload.to_string(), status: Status::Queued });
        id
    }

    /// Start the next job and return its id.
    pub fn next(&mut self) -> Option<u64> {
        let waiting = |job: &Job| match job.status {
            Status::Queued => Some(0),
            Status::Failed { attempts, .. } if attempts < MAX_ATTEMPTS => Some(attempts),
            _ => None,
        };
        let (failed, _, job) = self.jobs.iter_mut()
            .filter_map(|job| waiting(job).map(|failed| (failed, job.id, job)))
            .min_by_key(|(failed, id, _)| (*failed > 0, *id))?;
        job.status = Status::Running { failed };
        Some(job.id)
    }

    pub fn finish(&mut self, id: u64) -> Result<(), QueueError> {
        let job = self.running(id)?;
        job.status = Status::Done;
        Ok(())
    }

    /// End a running attempt without success.
    pub fn fail(&mut self, id: u64, reason: &str) -> Result<(), QueueError> {
        let job = self.running(id)?;
        if let Status::Running { failed } = job.status {
            job.status = Status::Failed { attempts: failed + 1, reason: reason.to_string() };
        }
        Ok(())
    }

    fn running(&mut self, id: u64) -> Result<&mut Job, QueueError> {
        let job = self.jobs.iter_mut().find(|job| job.id == id).ok_or(QueueError::Unknown(id))?;
        if matches!(job.status, Status::Running { .. }) {
            Ok(job)
        } else {
            Err(QueueError::NotRunning(id))
        }
    }
}
