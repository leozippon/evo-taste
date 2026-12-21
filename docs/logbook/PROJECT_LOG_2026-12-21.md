# Project log, 21 December 2026

## The next phase moves to Zenith

The user approved the build, the new families and the training pilot of [the refinement-run proposal](../design/refinement-run-proposal.md), and moved the phase to the Zenith platform with three instructions: prefer low-priority jobs and keep card-hours lean, scale the model and the data up where it makes sense with a small pilot first, and store data in a shared dataset directory under `lzp` only if the platform's rules allow it, otherwise in personal storage.

The proposal was revised accordingly. The population returns to sixteen members, the new families rise from sixteen to twenty-four, every member trains in a low-priority job of its own on one card, and the model and the size of the long run are checked in again after the pilot.

## What the platform allows

Read from the wrapper's rules in `~/compute` and from the platform's own description of its interface.

- **Jobs.** This account may submit low-priority training jobs only. They cost no card-hours, have no limit on the number of cards per user, and can be stopped at any moment. A job has no login. Its log is read through the interface, at most 1,000 lines, so a job writes its real output to storage.
- **Cards.** A100 with 80 GB in jobs of one, two or four cards. A second pool has cards with 96 GB in jobs of four or eight, on storage that is separate from ours.
- **Machines.** A development machine is charged to a weekly allowance of 168 card-hours that the user's other projects share. At most two cards at a time.
- **Storage.** Personal storage has a hard quota of 100 GiB, of which the user's other projects hold 71 GiB today. The published dataset disk is read-only for this account and publishing to it is an administrator's act. The platform's public area is mounted on every machine and job and is writable by everyone. The wrapper's rules forbid personal code, data and weights there, and no platform notice was found that says otherwise, so nothing of ours goes there.
- **Models on the published disk.** A 27B with the same architecture settings as ours, and larger models of the same family: a mixture-of-experts model of 122 billion parameters with 10 billion active, in 8-bit form 118 GiB.

## Setting up

- **Creating a machine.** The wrapper's documented fields are out of date against the platform's current interface. Eight requests were rejected before any machine was created: explicit mount flags and the storage mode `personal` are refused for interface tokens. The mode `auto` is accepted. The small CPU machine type had no free capacity, so the setup machine has one A100. A timer stops it after six hours.
- **A mistake of mine.** To see whether an unprivileged user could write to the public area, I ran a test that itself wrote: it created an empty file named `.x` there. I removed it about two minutes later. Nothing else of ours was written to the public area.
- **Driver.** The cards run driver 535 with CUDA 12.2. Our environment's CUDA 13 build sees the card once the compatibility libraries shipped in the image are on the library path.
- **Sandbox.** The containers forbid every kernel namespace, so the local sandbox cannot run there. A second sandbox is being built for such containers: an unprivileged user, a changed root directory, and a filter on system calls, with the same limits and scoring. Because the public area is writable by everyone, it must also keep a program from creating any file outside its own scratch directory.

## Work under way

Three developers work side by side on separate parts of the repository: the Zenith environment, the second sandbox and the job tooling, the design of the episode engine with credit by turn and members as resumable jobs, and the first twelve of the new families with the two corrected statements.
