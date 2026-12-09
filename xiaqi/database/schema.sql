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
    record_text text NOT NULL
);
