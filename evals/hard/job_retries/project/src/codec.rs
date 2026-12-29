use crate::job::{Job, Status};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(pub String);

pub fn encode(jobs: &[Job]) -> String {
    jobs.iter().map(|job| format!("{}|{}|{}\n", job.id, status(job.status), escape(&job.payload))).collect()
}

pub fn decode(text: &str) -> Result<Vec<Job>, CodecError> {
    text.lines().map(decode_line).collect()
}

fn status(status: Status) -> &'static str {
    match status {
        Status::Queued => "queued",
        Status::Running => "running",
        Status::Done => "done",
    }
}

fn decode_line(line: &str) -> Result<Job, CodecError> {
    let error = || CodecError(line.to_string());
    let fields: Vec<&str> = line.split('|').collect();
    let [id, status, payload] = fields[..] else { return Err(error()) };
    let status = match status {
        "queued" => Status::Queued,
        "running" => Status::Running,
        "done" => Status::Done,
        _ => return Err(error()),
    };
    Ok(Job {
        id: id.parse().map_err(|_| error())?,
        payload: unescape(payload).ok_or_else(error)?,
        status,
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
