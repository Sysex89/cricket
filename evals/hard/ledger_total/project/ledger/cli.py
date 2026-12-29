import sys

from ledger.export import to_json
from ledger.store import load
from ledger.summary import by_category, month_total


def euros(cents):
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100}.{abs(cents) % 100:02}"


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 3 and args[0] == "report":
        entries = load(args[1])
        for category, cents in by_category(entries, args[2]).items():
            print(f"{category:<12}{euros(cents):>10}")
        print(f"{'total':<12}{euros(month_total(entries, args[2])):>10}")
    elif len(args) == 2 and args[0] == "export":
        print(to_json(load(args[1])))
    else:
        sys.exit("usage: ledger report FILE MONTH | ledger export FILE")
