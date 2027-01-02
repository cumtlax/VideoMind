-- Preserve custom inputs linked from notes before removing generated copies.
UPDATE learning_notes n SET references_json = (
    SELECT jsonb_agg(CASE WHEN v.revision > 1 THEN
        (ref - 'revision') || jsonb_build_object('example', v.spec->'input'->>'example')
        WHEN v.revision = 1 THEN ref - 'revision' ELSE ref END ORDER BY ord)
    FROM jsonb_array_elements(n.references_json) WITH ORDINALITY AS r(ref, ord)
    LEFT JOIN visualizations v ON v.conversation_id=n.conversation_id
        AND v.visualization_id::text=ref->>'visualization_id'
        AND v.revision::text=ref->>'revision'
) WHERE n.references_json @> '[{"type":"visualization"}]';
DELETE FROM visualizations WHERE revision > 1;
ALTER TABLE visualizations
    DROP COLUMN revision, DROP COLUMN base_revision, DROP COLUMN request_id,
    DROP COLUMN spec, DROP COLUMN code, DROP COLUMN engine_version,
    DROP COLUMN result, DROP COLUMN total_steps;
ALTER TABLE visualizations ADD PRIMARY KEY (visualization_id);
