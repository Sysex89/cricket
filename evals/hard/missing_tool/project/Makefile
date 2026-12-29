all: lint convert

lint: units.def
	unitlint --strict units.def

convert: convert.c
	$(CC) -Wall -Wextra -o convert convert.c

test: all
	./convert 100 | grep -qx 212.0

.PHONY: all lint test
