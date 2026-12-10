.PHONY: install test test3 verify strategies studies figures anim all v3 clean
install:     ; pip install -r requirements.txt
test:        ; cd src && python3 smoke_test.py
test3:       ; cd v3/src && python3 smoke_test3.py
verify:      ; ./run_all.sh verify
strategies:  ; ./run_all.sh strategies
studies:     ; ./run_all.sh studies
figures:     ; ./run_all.sh figures
anim:        ; ./run_all.sh anim
all:         ; ./run_all.sh
v3:          ; ./run_all.sh v3
clean:       ; find . -name __pycache__ -prune -exec rm -rf {} + ; find . -name '*.nb[ic]' -delete
