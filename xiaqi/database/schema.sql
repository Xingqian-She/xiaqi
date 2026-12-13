CREATE TABLE experiment (
    singleton boolean PRIMARY KEY CHECK (singleton),
    format integer NOT NULL CHECK (format = 3),
    experiment_id text NOT NULL,
    config_hash text NOT NULL
);

CREATE TABLE rounds (
    round_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version text NOT NULL,
    model_step bigint NOT NULL,
    target integer NOT NULL CHECK (target > 0),
    selected integer[] NOT NULL,
    mixed boolean NOT NULL,
    skipped boolean NOT NULL DEFAULT false
);
CREATE INDEX rounds_version ON rounds(model_version, round_id DESC) WHERE mixed AND NOT skipped;

CREATE TABLE collections (
    collection_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    round_id bigint NOT NULL REFERENCES rounds,
    UNIQUE (round_id, collection_id)
);

CREATE TABLE games (
    game_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_step bigint NOT NULL,
    board_size smallint NOT NULL,
    komi double precision NOT NULL,
    ko_rule text NOT NULL,
    max_moves integer NOT NULL,
    move_count integer NOT NULL,
    black_result smallint NOT NULL,
    end_reason text NOT NULL,
    record_text text NOT NULL,
    round_id bigint,
    collection_id bigint,
    opening integer CHECK (opening >= 0),
    CHECK (num_nonnulls(round_id,collection_id,opening) IN (0,3)),
    FOREIGN KEY (round_id,collection_id) REFERENCES collections(round_id,collection_id),
    UNIQUE (round_id,opening)
);
