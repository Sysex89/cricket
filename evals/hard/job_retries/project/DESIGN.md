# Job queue

## Today

- A `Job` has an `id`, a `payload` and a `Status`: `Queued`, `Running` or `Done`.
- `Queue::next()` starts the oldest queued job: it becomes `Running` and its id is
  returned. Oldest means lowest id.
- `Queue::finish(id)` makes a running job `Done`.
- `codec` writes one job per line, `id|status|payload`, and reads it back. In a
  field, a backslash is written `\\`, a `|` is written `\p` and a line feed `\n`.
- `stats::count` counts jobs per status, `render::table` prints them.

## Retries

- New status `Status::Failed { attempts: u32, reason: String }`.
- `Queue::fail(&mut self, id: u64, reason: &str) -> Result<(), QueueError>` ends a
  running attempt. Like `finish`, it is an error for a job that is not running.
- A job may be attempted three times (`pub const MAX_ATTEMPTS: u32 = 3` in `queue`).
  After the first and second failure it is `Failed` and waits to be tried again;
  after the third it stays `Failed` for good.
- `Queue::next()` prefers queued jobs. When none is left it starts the waiting
  failed job with the fewest attempts, and among those the lowest id.
- Attempts are counted over the life of the job, also when the queue is saved and
  loaded between a failure and the next try, and while a retry is running. So a
  running job knows how many attempts failed before: `Status::Running` becomes
  `Status::Running { failed: u32 }`, 0 on the first try.
- The codec writes `failed:<attempts>:<reason>` as the status, with the reason
  escaped like every other field, and `running:<failed>` when `failed` is not 0. A
  first try is still written as plain `running`. Lines with an attempt count of 0
  or above three are a `CodecError`, and so is `running:<failed>` with a count of
  0 or above two.
- `Counts` gets `retrying` (failed, will be tried again) and `failed` (for good).
- `render::table` shows a failed job as `failed 2/3: <reason>` with line feeds in
  the reason shown as spaces, and a running retry as `running (try 2/3)`.
