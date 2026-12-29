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

# Asked of Cargo, and only when a recipe needs it: config can move target-dir.
BIN      = $(shell "$(CURDIR)/scripts/target-dir")/release/cricket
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
			'# Cricket reference docs' \
			'' \
			'A greppable doc store the agent consults across every project.' \
			'' \
			'Put two kinds of things here:' \
			'  - Personal notes: shell snippets, deploy steps, conventions you' \
			'    keep re-explaining.' \
			'  - Vendored library/API docs: text source the model may not know or' \
			'    has stale knowledge of (e.g. the SDL3 wiki, Godot doc/classes/*.xml,' \
			'    a library README/headers). Then "how do I X in SDL3?" is answered' \
			'    from here, not a guess.' \
			'' \
			'Cricket greps this directory (when not run with --confine). For large' \
			'doc sets use subfolders (sdl3/, godot4/) and one topic per file so grep' \
			'results stay sharp. Grep reads UTF-8 text only — vendor source, not PDFs.' \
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

eval:
	@python3 -m unittest evals.test_runner evals.test_hard_tasks
	@./evals/run.sh
