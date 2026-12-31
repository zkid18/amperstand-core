"""Top-level typer app for `amperstand-admin`.

Run on the box (over SSH) as the service user. Reads config from process env
plus an optional env-file (default `/etc/amperstand/env`). No HTTP surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from amperstand_core.server.admin_cli.commands import backup as backup_cmd
from amperstand_core.server.admin_cli.commands import check_sources as check_sources_cmd
from amperstand_core.server.admin_cli.commands import classifier as classifier_cmd
from amperstand_core.server.admin_cli.commands import feeds_sync as feeds_sync_cmd
from amperstand_core.server.admin_cli.commands import integrity as integrity_cmd
from amperstand_core.server.admin_cli.commands import mail as mail_cmd
from amperstand_core.server.admin_cli.commands import reindex as reindex_cmd
from amperstand_core.server.admin_cli.commands import repair_metadata as repair_metadata_cmd
from amperstand_core.server.admin_cli.commands import rerank_check as rerank_check_cmd
from amperstand_core.server.admin_cli.commands import rotate_key as rotate_key_cmd
from amperstand_core.server.admin_cli.commands import stats as stats_cmd
from amperstand_core.server.admin_cli.commands import vec_rebuild as vec_rebuild_cmd
from amperstand_core.server.admin_cli.config import DEFAULT_ENV_FILE, resolve_config

app = typer.Typer(
    name="amperstand-admin",
    help="Out-of-band admin for the amperstand vault server. Run via SSH on the box.",
    no_args_is_help=True,
    add_completion=False,
)


def _resolve(env_file_opt: Path | None):
    chosen = env_file_opt or DEFAULT_ENV_FILE
    return resolve_config(chosen)


EnvFileOpt = Annotated[
    Path | None,
    typer.Option(
        "--env-file",
        help="Path to KEY=VALUE env file. Defaults to /etc/amperstand/env if present.",
        exists=False,
    ),
]


@app.command()
def stats(env_file: EnvFileOpt = None) -> None:
    """Show vault size, doc count, oldest/newest, disk free, key status."""
    stats_cmd.run(_resolve(env_file))


@app.command(name="repair-metadata")
def repair_metadata(
    env_file: EnvFileOpt = None,
    apply: Annotated[bool, typer.Option("--apply", help="Write the changes. Without it, only list them.")] = False,
) -> None:
    """Move front matter at the top of a doc's text into its metadata, for docs with no source."""
    repair_metadata_cmd.run(_resolve(env_file), apply=apply)


@app.command(name="rotate-key")
def rotate_key(
    env_file: EnvFileOpt = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print what would happen without writing."),
    ] = False,
) -> None:
    """Mint a new AMPERSTAND_API_KEY and write it to the env file."""
    rotate_key_cmd.run(_resolve(env_file), dry_run=dry_run)


@app.command()
def backup(
    output: Annotated[
        str,
        typer.Argument(
            help="Output path for the .tar.gz, or '-' to stream to stdout.",
        ),
    ],
    env_file: EnvFileOpt = None,
) -> None:
    """Tar the vault data dir to a file or stdout (for piping to S3 etc.)."""
    backup_cmd.run(_resolve(env_file), output=output)


@app.command()
def integrity(
    env_file: EnvFileOpt = None,
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Also recompute content_hash per doc (slower)."),
    ] = False,
) -> None:
    """Walk every doc, verify it parses, ids match, indexes resolve."""
    integrity_cmd.run(_resolve(env_file), deep=deep)


@app.command(name="vec-rebuild")
def vec_rebuild(
    env_file: EnvFileOpt = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Drop the existing vec index and re-embed everything."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print scope without making API calls."),
    ] = False,
) -> None:
    """Backfill (or refresh) the semantic search vector index."""
    vec_rebuild_cmd.run(_resolve(env_file), force=force, dry_run=dry_run)


@app.command(name="rerank-check")
def rerank_check(
    specs: Annotated[
        list[str] | None,
        typer.Argument(
            help="Rerankers to try, as provider[:model], e.g. voyage:rerank-3 "
            "openrouter:cohere/rerank-4-pro openrouter:typesafe/jev-1.14. "
            "None: the configured reranker.",
            show_default=False,
        ),
    ] = None,
    env_file: EnvFileOpt = None,
    query: Annotated[
        str | None,
        typer.Option("--query", "-q", help="Rerank the vault's keyword hits for this query "
                     "instead of the built-in probe."),
    ] = None,
    show: Annotated[
        int,
        typer.Option("--show", help="With --query: how many results to print per reranker."),
    ] = 10,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Endpoint for hosts without a default URL "
                     "(tei, infinity, cohere_compatible)."),
    ] = None,
) -> None:
    """Try rerank providers: check key, endpoint and ranking before the server uses one."""
    rerank_check_cmd.run(_resolve(env_file), specs or [], query=query, show=show,
                         base_url=base_url)


classifier_app = typer.Typer(
    name="classifier",
    help="Newsletter classifier: retrain on user feedback, manage the model.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(classifier_app)


@classifier_app.command(name="retrain")
def classifier_retrain(
    env_file: EnvFileOpt = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Promote even if the candidate is worse on the holdout (overrides safety check).",
        ),
    ] = False,
) -> None:
    """Train a candidate from bundled + user feedback, promote if it doesn't regress."""
    classifier_cmd.run(_resolve(env_file), force=force)


@classifier_app.command(name="diff")
def classifier_diff(env_file: EnvFileOpt = None) -> None:
    """Show per-example holdout disagreements between current and candidate."""
    classifier_cmd.run_diff(_resolve(env_file))


@classifier_app.command(name="domains")
def classifier_domains(env_file: EnvFileOpt = None) -> None:
    """Show effective newsletter + promo domain lists (bundled + user override)."""
    classifier_cmd.run_domains(_resolve(env_file))


@app.command(name="feeds-sync")
def feeds_sync(
    env_file: EnvFileOpt = None,
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="Local server URL."),
    ] = "http://127.0.0.1:8765",
) -> None:
    """Trigger POST /feeds/sync against the local server (used by amperstand-feed-sync.service)."""
    feeds_sync_cmd.run(_resolve(env_file), base_url=base_url)


@app.command(name="check-sources")
def check_sources(
    env_file: EnvFileOpt = None,
    base_url: Annotated[
        str, typer.Option("--base-url", help="Local server URL.")
    ] = "http://127.0.0.1:8765",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print problems, send nothing.")] = False,
    test: Annotated[bool, typer.Option("--test", help="Send one test alert and stop.")] = False,
) -> None:
    """Alert when a source goes quiet, keeps failing or stops (amperstand-check-sources.timer)."""
    check_sources_cmd.run(_resolve(env_file), base_url=base_url, dry_run=dry_run, test=test)


@app.command(name="mail-watch")
def mail_watch(
    env_file: EnvFileOpt = None,
    base_url: Annotated[
        str, typer.Option("--base-url", help="Local server URL.")
    ] = "http://127.0.0.1:8765",
    interval: Annotated[int, typer.Option("--interval", help="Seconds between looks.")] = 30,
) -> None:
    """Save newsletters from every mail account as they arrive (amperstand-email-watch.service)."""
    mail_cmd.run_watch(_resolve(env_file), base_url=base_url, interval=interval)


@app.command(name="mail-add")
def mail_add(
    server: Annotated[str, typer.Option("--server", prompt="IMAP server")],
    email: Annotated[str, typer.Option("--email", prompt="Email address")],
    password: Annotated[
        str, typer.Option("--password", prompt="App password", hide_input=True)
    ],
    port: Annotated[int, typer.Option("--port")] = 993,
    mailbox: Annotated[str, typer.Option("--mailbox")] = "INBOX",
    name: Annotated[
        str | None, typer.Option("--name", help="Label for logs and alerts (default: the address).")
    ] = None,
) -> None:
    """Add a mail account, or change the password of one. Tries it before saving."""
    mail_cmd.run_add(
        server=server, email=email, password=password, port=port, mailbox=mailbox, name=name
    )


@app.command(name="mail-remove")
def mail_remove(email: Annotated[str, typer.Argument(help="Address of the account.")]) -> None:
    """Forget a mail account. What it brought in stays in the vault."""
    mail_cmd.run_remove(email)


@app.command(name="mail-allow")
def mail_allow(
    senders: Annotated[
        list[str] | None,
        typer.Argument(help="Addresses or @domains. None: list the allowlist."),
    ] = None,
    remove: Annotated[bool, typer.Option("--remove", help="Take them off instead.")] = False,
    env_file: EnvFileOpt = None,
) -> None:
    """Always save mail from these senders, or list those that are."""
    mail_cmd.run_allow(_resolve(env_file), senders or [], remove=remove)


@app.command(name="mail-status")
def mail_status(env_file: EnvFileOpt = None) -> None:
    """Show each watched mailbox: is it checked, newest mail, last save, last error."""
    mail_cmd.run_status(_resolve(env_file))


@app.command(name="mail-resync")
def mail_resync(
    since: Annotated[
        str, typer.Option("--since", help="Go back to mail from this date on (YYYY-MM-DD).")
    ],
    account: Annotated[
        str | None,
        typer.Option("--account", help="Account name as mail-status shows it. None: every account."),
    ] = None,
    env_file: EnvFileOpt = None,
) -> None:
    """Look again at old mail, read or unread. Newsletters already saved are not duplicated."""
    mail_cmd.run_resync(_resolve(env_file), since=since, account=account)


@app.command()
def reindex(env_file: EnvFileOpt = None) -> None:
    """Rebuild the metadata sidecar (.store/meta.db) from the markdown files."""
    reindex_cmd.run(_resolve(env_file))


if __name__ == "__main__":
    app()
