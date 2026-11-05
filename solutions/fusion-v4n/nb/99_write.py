# the ONLY writer of submission.csv (every build; C0 contract §7b). Cell 01 removed any stale file; every check runs first (the table
# against sample_submission.csv, no fixed molecule count; STRICT stage fallbacks; CLEAN loader refusals), then a temporary file and an
# atomic rename. Any failure raises and leaves no submission.csv.
import clean_guard
assert sub is not None, 'no final table: nothing is written'
if CFG['CLEAN']:
    assert not clean_guard.blocked(), f'CLEAN: a blocker path was requested: {clean_guard.blocked()}'
if CFG['STRICT'] and FAILS:
    raise RuntimeError('STRICT: ' + ' | '.join(FAILS))
clean_guard.write_submission(sub, list(samp.molecule_id), os.path.join(WORK, 'submission.csv'), fusion_core.validate)
log('submission.csv written:', len(sub), 'molecules (= sample_submission.csv)', '| stage fallbacks:', FAILS if FAILS else 'none')
sub.head()
