CREATE SCHEMA IF NOT EXISTS litellm_archive;
REVOKE ALL ON SCHEMA litellm_archive FROM PUBLIC;

CREATE TABLE IF NOT EXISTS litellm_archive.upload_objects (
    object_id uuid PRIMARY KEY,
    organization_id text NOT NULL CHECK (organization_id <> ''),
    storage_scope text NOT NULL,
    storage_team_id text NOT NULL DEFAULT '',
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    storage_path text NOT NULL UNIQUE,
    file_size bigint NOT NULL CHECK (file_size >= 0),
    media_type text,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((storage_scope = 'organization' AND storage_team_id = '') OR
           (storage_scope = 'team' AND storage_team_id <> '')),
    UNIQUE (organization_id, storage_scope, storage_team_id, sha256),
    UNIQUE (organization_id, object_id)
);

CREATE TABLE IF NOT EXISTS litellm_archive.upload_records (
    upload_id uuid PRIMARY KEY,
    object_id uuid NOT NULL,
    organization_id text NOT NULL,
    team_id text,
    user_id text,
    session_id text,
    litellm_call_id text,
    file_id text,
    original_filename text,
    media_type text,
    processing_failed boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (organization_id, object_id)
        REFERENCES litellm_archive.upload_objects (organization_id, object_id),
    CHECK (litellm_call_id IS NOT NULL OR file_id IS NOT NULL)
);
REVOKE ALL ON litellm_archive.upload_objects, litellm_archive.upload_records FROM PUBLIC;
CREATE INDEX IF NOT EXISTS upload_records_object_idx ON litellm_archive.upload_records (organization_id, object_id);
CREATE INDEX IF NOT EXISTS upload_records_call_idx ON litellm_archive.upload_records (litellm_call_id);
CREATE INDEX IF NOT EXISTS upload_records_file_idx ON litellm_archive.upload_records (file_id);
