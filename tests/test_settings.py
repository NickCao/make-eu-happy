from make_eu_happy.settings import Settings


def test_payload_is_deterministic_256_bits() -> None:
    settings = Settings(videoseal_message="make-eu-happy")
    first = settings.videoseal_bits
    second = Settings(videoseal_message="make-eu-happy").videoseal_bits

    assert len(first) == 256
    assert set(first) <= {0, 1}
    assert first == second
    assert first != Settings(videoseal_message="another-label").videoseal_bits
    assert len(settings.message_bits(96)) == 96
    assert settings.message_bits(96) == first[:96]
