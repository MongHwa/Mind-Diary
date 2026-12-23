// UNO Q MCU: Python(MPU)이 보낸 감정 번호를 LED 매트릭스(8x13)에 아이콘으로 표시
// UNO Q MCU: show the emotion number sent by Python (MPU) as an icon on the LED matrix (8x13)
// Python: Bridge.call("show_emotion", 번호)
// Python: Bridge.call("show_emotion", number)
// 0 중립 · 1 기쁨 · 2 슬픔 · 3 분노 · 4 공포 · 5 혐오 · 6 놀람 · 7 듣는 중 · 8 분석 중
// 0 neutral · 1 happy · 2 sad · 3 angry · 4 fearful · 5 disgust · 6 surprised · 7 listening · 8 analyzing
#include "Arduino_RouterBridge.h"
#include <Arduino_LED_Matrix.h>

Arduino_LED_Matrix matrix;

const uint8_t ROWS = 8;
const uint8_t COLS = 13;
const int N_ICONS = 9;

// '#' = 켜짐, '.' = 꺼짐. 한 줄에 13칸
// '#' = on, '.' = off. 13 cells per row
const char* ICONS[N_ICONS][ROWS] = {
  { // 0 중립: 일자 입 / 0 neutral: straight mouth
    ".............",
    "...#.....#...",
    "...#.....#...",
    ".............",
    ".............",
    "...#######...",
    ".............",
    "............." },
  { // 1 기쁨: 웃는 입 / 1 happy: smiling mouth
    ".............",
    "...#.....#...",
    "...#.....#...",
    ".............",
    ".#.........#.",
    "..#.......#..",
    "...#######...",
    "............." },
  { // 2 슬픔: 처진 눈썹 + 내려간 입 / 2 sad: drooping eyebrows + downturned mouth
    "..##.....##..",
    "....#...#....",
    "...#.....#...",
    ".............",
    "...#######...",
    "..#.......#..",
    ".#.........#.",
    "............." },
  { // 3 분노: 안쪽으로 내려간 눈썹 + 꽉 다문 입 / 3 angry: eyebrows angled inward + tightly closed mouth
    ".##.......##.",
    "...##...##...",
    "...#.....#...",
    ".............",
    "....#####....",
    "...#.....#...",
    "..#.......#..",
    "............." },
  { // 4 공포: 올라간 눈썹 + 떨리는 입 / 4 fearful: raised eyebrows + trembling mouth
    "...##...##...",
    ".##.......##.",
    "..##.....##..",
    ".............",
    "..#.#.#.#.#..",
    ".#.#.#.#.#.#.",
    ".............",
    "............." },
  { // 5 혐오: 찡그린 눈 + 비뚤어진 입 / 5 disgust: squinting eyes + crooked mouth
    ".............",
    "..###...###..",
    ".............",
    ".............",
    "........###..",
    "...#####...#.",
    "..#..........",
    "............." },
  { // 6 놀람: 큰 눈 + 동그란 입 / 6 surprised: big eyes + round mouth
    "..##.....##..",
    "..##.....##..",
    ".............",
    ".....###.....",
    "....#...#....",
    "....#...#....",
    ".....###.....",
    "............." },
  { // 7 듣는 중: 소리 막대 / 7 listening: sound bars
    "......#......",
    "....#.#.#....",
    "..#.#.#.#.#..",
    "#.#.#.#.#.#.#",
    "#.#.#.#.#.#.#",
    "..#.#.#.#.#..",
    "....#.#.#....",
    "......#......" },
  { // 8 분석 중: 점 세 개 / 8 analyzing: three dots
    ".............",
    ".............",
    ".............",
    "..##..##..##.",
    "..##..##..##.",
    ".............",
    ".............",
    "............." }
};

uint8_t frame[ROWS * COLS];
volatile int pending = 8;   // 모델을 불러오는 동안 '분석 중' 표시 / Show 'analyzing' while the model loads
int current = -1;

void buildFrame(int idx) {
  for (uint8_t r = 0; r < ROWS; r++)
    for (uint8_t c = 0; c < COLS; c++)
      frame[r * COLS + c] = (ICONS[idx][r][c] == '#') ? 7 : 0;
}

// Python에서 호출. 화면 갱신은 loop()에서 한다
// Called from Python. The display is refreshed in loop()
void show_emotion(int idx) {
  if (idx >= 0 && idx < N_ICONS) pending = idx;
}

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(3);   // 밝기 0~7 / Brightness 0-7
  matrix.clear();
  Bridge.begin();
  Bridge.provide("show_emotion", show_emotion);
}

void loop() {
  int p = pending;
  if (p != current) {
    buildFrame(p);
    current = p;
  }
  matrix.draw(frame);
  delay(20);
}
