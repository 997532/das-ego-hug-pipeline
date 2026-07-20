from hug.utils import data_keys


def test_public_assets_exist_in_source_checkout() -> None:
    assert data_keys.NORM_STATS_FILE.is_file()
    assert data_keys.MANO_RIGHT_MESH_FACES_FILE.is_file()
    assert data_keys.MANO_RIGHT_SHAPE_FILE.is_file()
