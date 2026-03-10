.PHONY: install
install:
	./install.sh

.PHONY: clean
clean:
	@read -p "This will remove all artifacts, checkpoints, and exports. Are you sure? (y/n) " confirm; \
	if [ "$$confirm" = "y" ]; then \
		rm -rf artifacts; \
		rm -rf checkpoints; \
		rm -rf exports; \
	fi

.PHONY: push-hf
push-hf:
	hf upload Ligul/capri ./exports/capri_hf . --repo-type model