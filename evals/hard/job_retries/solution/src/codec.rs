use crate::job::{Job, Status};
use crate::queue::MAX_ATTEMPTS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(pub String);

pub fn encode(jobs: &[Job]) -> String {
    jobs.iter().map(|job| format!("{}|{}|{}\n", job.id, status(&job.status), escape(&job.payload))).collect()
}

pub fn decode(text: &str) -> Result<Vec<Job>, CodecError> {
    text.lines().map(decode_line).collect()
}

fn status(status: &Status) -> String {
    match status {
        Status::Queued => "queued".into(),
        Status::Running { failed: 0 } => "running".into(),
        Status::Running { failed } => format!("running:{failed}"),
        Status::Failed { attempts, reason } => format!("failed:{attempts}:{}", escape(reason)),
        Status::Done => "done".into(),
    }
}

fn decode_status(text: &str) -> Option<Status> {
    let count = |text: &str, most| text.parse().ok().filter(|n| (1..=most).contains(n));
    Some(match text.split_once(':') {
        None => match text {
            "queued" => Status::Queued,
            "running" => Status::Running { failed: 0 },
            "done" => Status::Done,
            _ => return None,
        },
        Some(("running", failed)) => Status::Running { failed: count(failed, MAX_ATTEMPTS - 1)? },
        Some(("failed", rest)) => {
            let (attempts, reason) = rest.split_once(':')?;
            Status::Failed { attempts: count(attempts, MAX_ATTEMPTS)?, reason: unescape(reason)? }
        }
        Some(_) => return None,
    })
}

fn decode_line(line: &str) -> Result<Job, CodecError> {
    let error = || CodecError(line.to_string());
    let fields: Vec<&str> = line.split('|').collect();
    let [id, status, payload] = fields[..] else { return Err(error()) };
    Ok(Job {
        id: id.parse().map_err(|_| error())?,
        payload: unescape(payload).ok_or_else(error)?,
        status: decode_status(status).ok_or_else(error)?,
    })
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('|', "\\p").replace('\n', "\\n")
}

fn unescape(text: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '\\' => match chars.next()? {
                '\\' => '\\',
                'p' => '|',
                'n' => '\n',
                _ => return None,
            },
            c => c,
        });
    }
    Some(out)
}
