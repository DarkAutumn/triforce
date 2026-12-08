/* input.h: controller buttons (ButtonsDown, ButtonsPressed) and the controller port. */
#ifndef ZELDA_INPUT_H
#define ZELDA_INPUT_H

/* Button bits as the game stores them: the first button read (A) ends up in bit 7. */
#define Button_A       0x80
#define Button_B       0x40
#define Button_Select  0x20
#define Button_Start   0x10
#define Button_Up      0x08
#define Button_Down    0x04
#define Button_Left    0x02
#define Button_Right   0x01
#define Buttons_None   0x00

#define Controller_1   0       /* index of ButtonsDown / ButtonsPressed, and offset from Ctrl1 to its port */
#define Controller_2   1

/* Ctrl1 written 1 then 0: both controllers latch their buttons, then each read of the port shifts out one. */
#define Strobe_On      1
#define Strobe_Off     0
#define ButtonsPerRead 8

/* One read of a controller port: bit 0 is the standard controller's button, bit 1 the expansion port's. */
#define Port_StandardBit   0x01
#define Port_ExpansionBit  0x02

#endif
