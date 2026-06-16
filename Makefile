# Cricket build system.
#
# Common targets:
#   make build       cargo build --release
#   make test        run the test suite
#   make dist        build + install cricket onto your PATH (alias: make install)
#   make uninstall   remove the installed binary and wrapper
#
# Install locations (override on the command line, e.g. `make dist PREFIX=/usr/local`):
#   PREFIX        install prefix                      (default: ~/.local)
#   BINDIR        where the binary/wrapper land       (default: $(PREFIX)/bin)
#   CRICKET_HOME  where cricket keeps its data/docs   (default: ~/.cricket)
#   DESTDIR       staging root for packaging          (default: empty)

PREFIX      ?= $(HOME)/.local
BINDIR      ?= $(PREFIX)/bin
CRICKET_HOME ?= $(HOME)/.cricket
DOCSDIR      := $(CRICKET_HOME)/docs

BIN     := target/release/cricket
WRAPPER := $(CURDIR)/scripts/cricket-run

.PHONY: all build test dist install uninstall clean run help

all: build

help:
	@echo "targets: build test dist install uninstall clean run"
	@echo "install prefix: $(BINDIR)  (override with PREFIX= or BINDIR=)"
	@echo "docs dir:       $(DOCSDIR)"

build:
	cargo build --release

test:
	cargo test

# Build and install. The binary is copied; the cricket-run wrapper is *symlinked*
# so it can still resolve this repo (and read its key file) from its real path.
# The personal docs dir is seeded but never clobbered.
dist: build
	@mkdir -p "$(DESTDIR)$(BINDIR)"
	install -m 0755 "$(BIN)" "$(DESTDIR)$(BINDIR)/cricket"
	ln -sf "$(WRAPPER)" "$(DESTDIR)$(BINDIR)/cricket-run"
	@mkdir -p "$(DOCSDIR)"
	@if [ ! -e "$(DOCSDIR)/README.md" ]; then \
		printf '%s\n' \
			'# Cricket personal docs' \
			'' \
			'Drop notes here for things you use often: shell snippets, project' \
			'conventions, command incantations, API quirks — anything you would' \
			'otherwise re-explain to the agent.' \
			'' \
			'Cricket greps this directory (when not run with --confine), so a' \
			'request like "deploy the way I usually do" can find your note here' \
			'instead of asking you. One topic per file keeps grep results sharp.' \
			> "$(DOCSDIR)/README.md"; \
		echo "seeded $(DOCSDIR)/README.md"; \
	fi
	@echo ""
	@echo "installed: $(DESTDIR)$(BINDIR)/cricket"
	@echo "           $(DESTDIR)$(BINDIR)/cricket-run -> $(WRAPPER)"
	@echo "docs:      $(DOCSDIR)  (add your notes here)"
	@case ":$$PATH:" in \
		*":$(BINDIR):"*) ;; \
		*) echo ""; echo "note: $(BINDIR) is not on your PATH — add it to run 'cricket' directly";; \
	esac

install: dist

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/cricket" "$(DESTDIR)$(BINDIR)/cricket-run"
	@echo "removed cricket and cricket-run from $(DESTDIR)$(BINDIR)"
	@echo "left your data in $(CRICKET_HOME) untouched (remove it by hand if you want it gone)"

clean:
	cargo clean

run:
	cargo run --release --
