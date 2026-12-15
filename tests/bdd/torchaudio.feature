Feature: Torchaudio lessons
  As an audio ML learner
  I want core torchaudio topics that run offline
  So that I can practice without downloads or GPUs

  Scenario: Mel spectrogram shape contract
    Given a 1 second 16kHz sine wave
    When I compute a 64-mel spectrogram
    Then the output shape is 1 x 64 x 81

  Scenario: Tiny classifier beats chance on synthetic tones
    Given synthetic 220/440/880 Hz tone classes
    When I train the tiny CNN briefly
    Then test accuracy exceeds chance
