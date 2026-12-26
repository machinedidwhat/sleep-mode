# SLEEP MODE

An old NES falls asleep and has a nightmare. You are in it. Find the door that says EXIT.

**[Play it in your browser](https://machinedidwhat.github.io/sleep-mode/)**, a phone is fine too. Or [download the cartridge](sleep.nes) and open it in an NES emulator.

![Walking down a yellow corridor. Pause, and something tall is standing there. Unpause, and the corridor is empty again](demo.gif)

> There is a loud scream when it catches you, and the screen flashes.

There is no map on this cartridge. A small neural network looks at the last picture and at the button you hold, and decides what the next picture will be. It does that 15 times a second, on the console's own 8-bit CPU. Walk forward and it dreams up more corridor. Turn around and the place you came from may not be there any more.

This is the idea behind the AI-generated Minecraft and DOOM demos ([Oasis](https://oasis-model.github.io/), [GameNGen](https://gamengen.github.io/)), only very, very small.

Ten rooms, ten rules. The console tells you the rule before you go in. A full run takes 5 to 10 minutes.

## What is inside

| | |
|---|---|
| Network | 268,352 weights, one byte each |
| It sees | the last picture as 17 numbers from 0 to 7, and the button |
| It answers | the next picture as 17 numbers from 0 to 7 |
| It remembers | those 17 numbers and nothing else, 51 bits |
| Speed | 15 pictures a second, the network takes about 63,000 CPU cycles for each |
| CPU | the one in the NES, 1.79 MHz, it cannot multiply |
| RAM | the 2 KB in the console, nothing extra on the cartridge |
| Cartridge | 512 KB, mapper 2 (UNROM) |

## How it dreams

The first of the 17 numbers says where you are inside a move: standing, a quarter of a step in, half a turn in, or going through a door. The other 16 describe the picture from left to right. It is cut into 8 vertical strips, and every strip is two layers of cut-out pieces, like a collage. Pick a piece for the back, pick a piece for the front, 8 to choose from each time.

The network picks those numbers one by one. The middle of the picture goes first and every next strip already knows what the ones before it look like, so walls line up.

A 6502 has no multiply instruction, so the network is built out of things it can do. Take a table row for every number of the last picture and one for the button, and add them up: 96 sums. Split them into 12 groups of 8 and let only the biggest one in each group through. Add up the rows of the 12 winners, throw in some noise, take the biggest. That is one number of the next picture. Add its own row to the 96 sums and go for the next one, 17 times in all. It comes to about five thousand additions of single bytes per picture and not one multiplication.

It learned by watching 1.6 million pictures of somebody wandering around yellow rooms that [world.py](src/world.py) makes up. Nobody told it that walls are solid or that a turn has four quarters. Then it was trained some more with every weight rounded to the byte it would get on the cartridge. All together that is about 40 minutes on a laptop with an RTX 3050.

## What is not the network

- The rules, the creature, the lights and the sound are ordinary 6502 code.
- The letters on the EXIT signs are sprites. The network draws the sign but smears the letters.
- When an exit is in sight, the cartridge holds on to the few numbers that show it, and the network fills in everything else. It only remembers the last picture, so without that it kept losing the door on the way there.
- For the first few seconds of a room the doors are taken out of the dream. Otherwise a third of the wins was plain luck.

## The rules

<details>
<summary>What the ten rules really mean (spoilers)</summary>

| The console says | What it means |
|---|---|
| PAUSE TO SEE IT. IT MOVES ONLY IN PAUSE. | You cannot see it while you play, but you cannot walk through it either. Pause shows where it is. Pause is also the only time it comes closer. |
| IT HEARS YOUR BUTTONS. HOLD. DON'T TAP. | Every press of a button is one step towards you. Hold forward and press as little as you can. |
| SOME EXITS ARE FAKE. IT CAN'T SPELL. | Some signs say EIXT. Walk into one of those and it has you. Right up close you cannot see the letters, so step back and read. |
| IT KNOWS WHICH WAY YOU WILL TURN. | The game remembers your turns and guesses the next one. A good guess brings it closer. |
| WHAT YOU DON'T SEE DOESN'T EXIST. | It shows up ahead and runs at you. Turn away at once. |
| I CAN DRAW ONLY 8 LIGHTS. IT IS THE 9TH. A: PUT ONE OUT | A real limit of the console: eight sprites on a line and no more. With eight lights on there is no room left to draw the thing in front of you. Put one out and you see its eyes, and it freezes. |
| IT GOT OUT OF THE DREAM. HURRY. | It is at the bottom of the screen now, walking to the sleeping console. |
| WALK ONLY WHILE I SNORE. | When it is quiet, stand still. That is when it walks. |
| DO NOT PRESS WHAT IT ASKS. | At first it asks for A, later for the buttons you need to walk. Let go before the sign stops blinking. |
| THIS ROOM IS SAFE. | The console did not write this one. |

RESET does not wake the console up. You keep the room, and it gets a step closer.

</details>

## Controls

The D-pad walks and turns, START is pause, A puts out a light in room six. SELECT skips the room you are in, which is handy if you just want to look around. In the browser you can change the keys.

If your emulator has an option to remove the sprite limit, leave it off. Room six is built on that limit.

## Build it yourself

```
pip install numpy torch numba pillow
cd src
python rom.py q96       # builds sleep.nes, byte for byte the same file
python check.py         # runs the cartridge in an emulator and compares every number with the Python copy of the network
python dreams.py q96    # the network dreaming on its own, see data/dreams_q96.png
python player.py 7      # a test player goes through the game, 7 is a random seed
```

No GPU needed for that. The test player only uses what a person could see or hear and reacts as slowly as a person does. The game is tuned so that it gets caught five or six times before it is out.

To train the network from nothing:

```
python frames.py 1000 32 1 frames
python frames.py 250 24 2 frames_t
python tiles.py                        # 208 tiles that are enough to draw every room
python collage.py 8 collage 8 8 12     # cut-out pieces for the strips
python words.py collage .8 1000 words_1
python words.py collage .8 5000 words_2
python words.py collage .035 900 words_t
python net.py n96 96 12                # 12 minutes of training
python finetune.py n96 q96 10 3.2      # 10 more, rounded to bytes
python hold.py collage
python depth.py collage
python erase.py collage
python rom.py q96
```

`rom.py` has the main loop, `net6502.py` is the network in 6502 assembly, `rules.py` has the ten rooms, `sound.py` makes the lullaby and the scream, `art.py` and `creature.py` draw everything else. The assembler and the emulator are in there too.

## What it is not

It is not smart. It has seen yellow rooms and nothing else, and it forgets them as soon as they are off the screen. For a bad dream that seemed about right.

I have only run it in emulators: FCEUmm and the one in this repository. I have not tried a real console. Nintendo's own boards of this type stopped at 256 KB and this one needs 512, so it takes a flash cartridge. If you have one and it works, I would love to see a photo.

## Credits

- Font: [font8x8](https://github.com/dhepper/font8x8) by Daniel Hepper, public domain
- The web page runs [FCEUmm](https://github.com/libretro/libretro-fceumm) (GPL-2.0) through [Nostalgist.js](https://github.com/arianrhodsandlot/nostalgist) (MIT)

Everything else, the rooms, the creature, the lullaby and the scream, is made by the code in this repository.

NES is a trademark of Nintendo. This is a hobby project and has nothing to do with them.
