# Git Notes

Git is a distributed version control system that records snapshots of a project over time. Each commit is a snapshot with a message explaining why the change was made, plus a pointer to its parent commit. Because every clone contains the full history, most Git operations work offline without a server.

The staging area, also called the index, holds the changes that will go into the next commit. Running git add moves changes from the working tree into the staging area, and git commit records whatever is staged. Staging lets a programmer split unrelated edits in the same file into separate, focused commits.

A branch is a movable pointer to a commit, so creating a branch is cheap and does not copy the project. Developers usually make a feature branch for each piece of work and merge it back into the main branch when it is ready. The HEAD pointer records which branch or commit is currently checked out.

Merging combines the histories of two branches into a new merge commit. A merge conflict happens when both branches changed the same lines in different ways, and Git cannot decide which version to keep. A person must edit the conflicted file, choose the correct content, and then complete the merge.

Rebasing replays the commits of one branch on top of another branch, producing a straighter, linear history. Rebasing rewrites commit hashes, so a branch that other people have already pulled should not be rebased. Merging preserves the true history, while rebasing keeps the history tidy at the cost of rewriting it.

A remote is a named reference to a copy of the repository hosted elsewhere, commonly called origin. Pushing uploads local commits to the remote, and pulling downloads remote commits and merges them into the current branch. Fetching downloads remote commits without merging, which lets a developer inspect incoming changes first.

A pull request is a hosted proposal to merge one branch into another, with discussion and review attached to the diff. Reviewers read the changed lines, leave comments, and approve or request changes before the merge. Automated checks such as tests and linters often must pass before a pull request can be merged.

Git ignore rules in a gitignore file list paths that Git should not track, such as build output, dependency folders, and local environment files. Secrets such as API keys should never be committed, because removing them from history later is difficult and they must be treated as leaked. A committed secret should be rotated immediately rather than merely deleted.

The git log command shows the commit history, and git diff shows the exact line changes between two states. Git blame annotates each line of a file with the commit that last changed it, which helps find why a line exists. Reverting creates a new commit that undoes an earlier commit, which is safer on shared branches than resetting history away.
