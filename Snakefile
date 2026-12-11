# MolShift-CP experiment DAG. One target per phase.
# Empty bodies are deliberate: each phase fills its own rule when it runs.

rule all:
    input: "reports/phase9_LOCK.md"

rule phase1:
    output: "reports/phase1_LOCK.md"
    shell: "echo 'phase1 is run by hand; see the Phase 1 plan' && false"

rule phase2:
    output: "locks/phase2.lock.json"
    shell: "echo 'not implemented' && false"

rule phase3:
    output: "locks/phase3.lock.json"
    shell: "echo 'not implemented' && false"

rule phase4:
    output: "locks/phase4.lock.json"
    shell: "echo 'not implemented' && false"

rule phase5:
    output: "locks/phase5.lock.json"
    shell: "echo 'not implemented' && false"

rule phase6:
    output: "locks/phase6.lock.json"
    shell: "echo 'not implemented' && false"

rule phase7:
    output: "locks/phase7.lock.json"
    shell: "echo 'not implemented' && false"

rule phase8:
    output: "locks/phase8.lock.json"
    shell: "echo 'not implemented' && false"

rule phase9:
    output: "reports/phase9_LOCK.md"
    shell: "echo 'not implemented' && false"
