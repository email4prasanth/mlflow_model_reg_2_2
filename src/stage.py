import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

MODEL_NAME = "water_potaility_rf"

# Canonical promotion flow: candidate -> staging -> champion -> archived
STATES = ["candidate", "staging", "champion", "archived"]

# All aliases used by this lifecycle
ALL_ALIASES = ["candidate", "staging", "champion"]


def get_current_state(version_info):
    """Derive a readable state from aliases / tags."""
    aliases = version_info.aliases or []
    tags = version_info.tags or {}

    # Priority: champion > staging > candidate > archived
    if "champion" in aliases:
        return "Champion"
    if "staging" in aliases:
        return "Staging"
    if "candidate" in aliases:
        return "Candidate"
    if tags.get("status") == "archived":
        return "Archived"
    return "None"


def display_versions(model_name):
    """Print total count and details of every version."""
    versions = client.search_model_versions(f"name='{model_name}'")
    versions = sorted(versions, key=lambda v: int(v.version))

    print("=" * 78)
    print(f"Model: {model_name}")
    print(f"Total versions: {len(versions)}")
    print("=" * 78)
    print(f"{'Version':<10}{'State':<14}{'Aliases':<24}{'Status Tag':<16}")
    print("-" * 78)
    for v in versions:
        state = get_current_state(v)
        aliases = ", ".join(v.aliases) if v.aliases else "-"
        status = (v.tags or {}).get("status", "-")
        print(f"{v.version:<10}{state:<14}{aliases:<24}{status:<16}")
    print("=" * 78)
    return versions


def _remove_all_aliases(model_name, version):
    """Remove every alias currently pointing to this version."""
    try:
        v = client.get_model_version(model_name, version)
        for alias in (v.aliases or []):
            client.delete_registered_model_alias(model_name, alias)
    except Exception:
        pass


def archive_version(model_name, version):
    """Archive: strip all aliases and tag status=archived."""
    _remove_all_aliases(model_name, version)
    client.set_model_version_tag(
        name=model_name, version=version, key="status", value="archived"
    )


def _promote(model_name, version, alias, status):
    """Generic promotion: set the alias, remove other lifecycle aliases, update tag."""
    # Remove this version's previous lifecycle aliases
    for a in ALL_ALIASES:
        if a != alias:
            try:
                # Only delete if it actually points to this version
                cur = client.get_model_version_by_alias(model_name, a)
                if int(cur.version) == int(version):
                    client.delete_registered_model_alias(model_name, a)
            except Exception:
                pass

    client.set_registered_model_alias(
        name=model_name, alias=alias, version=version
    )
    client.set_model_version_tag(
        name=model_name, version=version, key="status", value=status
    )


def move_version(model_name, version, target):
    """Move a chosen version to the chosen state."""
    target = target.lower()

    if target == "candidate":
        _promote(model_name, version, "candidate", "candidate")
        print(f"Version {version} -> Candidate")

    elif target == "staging":
        _promote(model_name, version, "staging", "staging")
        print(f"Version {version} -> Staging")

    elif target == "champion":
        # Archive the previous champion (if a different version)
        try:
            prev = client.get_model_version_by_alias(model_name, "champion")
            if int(prev.version) != int(version):
                archive_version(model_name, prev.version)
                print(f"Previous champion version {prev.version} archived")
        except Exception:
            pass  # no previous champion

        _promote(model_name, version, "champion", "champion")
        print(f"Version {version} -> Champion")

    elif target == "archived":
        archive_version(model_name, version)
        print(f"Version {version} -> Archived")

    else:
        print(f"Unknown target state: {target}. Use {STATES}.")


def main():
    versions = display_versions(MODEL_NAME)
    if not versions:
        print("No versions found.")
        return

    valid_versions = [int(v.version) for v in versions]

    # --- Choose version ---
    while True:
        try:
            chosen = int(input(f"\nChoose version to move {valid_versions}: "))
            if chosen in valid_versions:
                break
            print("Invalid version. Try again.")
        except ValueError:
            print("Please enter a number.")

    # --- Choose state ---
    while True:
        target = input(f"Choose target state {STATES}: ").strip().lower()
        if target in STATES:
            break
        print("Invalid state. Try again.")

    move_version(MODEL_NAME, chosen, target)

    # --- Show updated table ---
    print("\nUpdated model versions:")
    display_versions(MODEL_NAME)


if __name__ == "__main__":
    main()