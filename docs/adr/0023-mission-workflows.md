# 23. Mission workflows

Date: 2027-01-02 · Status: proposed

## Context

Lior asked (2 Jan 2027) for ongoing missions: a registration mission that runs by itself on
images as they come, from a folder, from an image archive as they enter it, from an archive's
past, or from its past and then on. The user sets how often to check and how to be told.
Workflows register images only; they detect nothing in them.

## Decision

- **A workflow is a mission without its images** (the job profile watch folders use), a source
  of images, a check interval and an alert choice (`georeg.workflow`). The web app's mission
  form makes one: Runs, *As a workflow*.
- **Four modes**: `folder`, `online`, `historic`, `hybrid`. The archives are the saved image
  catalogues: a site's own database takes part as a STAC catalogue.
- **One job for each workflow**: every image found over its area is added to that job (Lior,
  2 Jan 2027: an image that fits a job's area "is added to an existing job"). The first image
  starts the job; the next ones join it whether it is running or has ended, and then only they
  run (`Orchestrator.extend`). Each finishes or fails alone, and the alert is for each image.
- **Each image is corrected on its own**, against the orthophoto. A joint adjustment would
  change results that are already out each time an image joins. So a workflow needs an
  orthophoto, and takes no ground control points and no joint adjustment.
- **Each image has its own heights and orthophoto** (`MissionImage.ground`) where the mission
  names none: what was fetched for the first images does not cover the next ones.
- **New in an archive means not there at an earlier check**, not taken lately: products enter
  archives days late. Each check looks back to 30 days before the last one, and what the
  first check finds is left alone (`online`) or taken (`hybrid`).
- **Only what the account holds is downloaded**, as in image search. Nothing is ordered. A
  product found before it is delivered is listed, and taken once a later check sees it is.
- **A workflow never takes results**: job folders in any workflow's output are left out, since
  a registered copy carries an RPC and would be registered again, without end.
- **Movies and radar images are ignored**: georeg has no method for them (Lior, 2 Jan 2027).
  A product is known for radar by its catalogue's own fields.
- **Kept with the queue** in PostgreSQL, or in the server's own file without one. The leading
  coordinator runs them.

## Consequences

- Watch folders stay as they are, for the API. Workflows do not share their list of files
  taken: two workflows on one folder each take every image.
- A file is taken once its folder has stopped changing, about 30 seconds after the check that
  first sees it, whatever the interval.
- A product that enters an archive more than 30 days after it was taken is missed.
- Without PostgreSQL the queue is in memory: a restart loses running jobs, and their items
  show as failed, with a button to try again. Two servers of one account share the file, and
  would both run its workflows: run one.
- A workflow's job holds 1,000 images (times areas), 100,000 tasks and 8 MB of mission. When
  it is full, or the server's classification marking has changed, the workflow goes on in
  another.
- An image tried again is registered with the heights and orthophoto it had.
- Stopping the job does not stop its workflow: the next image found runs in the same job.
  Deleting the job does not either: the next image starts another.
- A job that images join while it runs goes behind the jobs already waiting, so that a busy
  workflow does not hold up other users' work.
- Every worker must run this version before a workflow is used: an earlier one cannot read a
  mission whose images have their own ground. Other missions are as they were.
- Alerts show in the open web app only. There is no e-mail.
