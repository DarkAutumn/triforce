; ============================================================================
; FILE:     bank4/zelda-guard-fire.asm   BANK: 4 (switchable, $8000-$BFFF)
; UPSTREAM: Z_04.asm 9587-9669
; SUBJECTS: DeadDummy, FirePrison, Zelda
; TOPIC:    Zelda (type $37): waits for Link to stand in front of her, then starts the ending
;           (mode $13). Fire prison (type $3F): the four killable fires around her. The helper
;           that turns a dying object into a dead dummy (type $5D).
; SEE ALSO: bank4/zelda-lanmola-inits.asm (Zelda_Init and the positions of Zelda and the fires);
;           bank2/mode13-ending-init.asm (mode $13, which this file starts);
;           bank7/object-update-table.asm (Obj_EndMetastate: what type $5D changes at the end of a
;           death); bank7/object-stubs-destroy-monster.asm (DeadDummy_StartDeathSparkle); bank4/patra.asm and
;           bank4/lanmola.asm (other users of DeadDummy_SetObjType and FirePrison_Update_Return).
; KEY FACTS:
;   - Zelda triggers when Link's X is $70-$80 and his Y is exactly $95. Nothing else is tested: the
;     code does not ask whether the prison fires are dead (Zelda_Update).
;   - On the trigger Link is halted (ObjState $40), moved to ($88, $88) facing left, song request $06
;     (Zelda's song) is made and Zelda's timer is set to $80 frames (Zelda_Update).
;   - When that timer runs out the game goes to mode $13, submode 0, with the tile map filled with
;     blank tile $24 (Zelda_State1WaitForEnding).
;   - A prison fire is an ordinary collision target: it hurts Link on contact (damage byte $80 of
;     type $3F in Damage_ObjTypeDamageToLink: half a heart) and can be killed (HP $10 from
;     Obj_TypeHpPairs; its invincibility mask is 0). It is never moved by knockback. When it
;     dies its type becomes $5D (FirePrison_Update).
;   - A type $5D death does not advance WorldKillCycle and does not add to RoomKillCount
;     (DeadDummy_SetObjType, Obj_EndMetastate).
; CONTENTS: (generated; L = line in this file)
;   L0042 Zelda_Update               code  Draws Zelda and, once Link stands in front of her, halts him and starts the fanfare.
;   L0081 Zelda_Update_Return        code  Shared return of Zelda_Update and Zelda_State1WaitForEnding.
;   L0093 Zelda_State1WaitForEnding  code  Zelda state 1: draws Link once, then switches the game to mode $13.  The code reads Zelda's timer after
;   L0123 FirePrison_Update          code  Animates a prison fire and checks it against Link and his weapons; a killed fire becomes type $5D.
;   L0133 DeadDummy_SetObjType       code  Changes the object in slot X to type $5D (dead dummy); its dying metastate carries on.
;   L0138 FirePrison_Update_Return   code  Shared return of FirePrison_Update (also used by Lanmola_Update).
; ============================================================================

; ----------------------------------------------------------------------------
; Draws Zelda and, once Link stands in front of her, halts him and starts the fanfare.
; IN:   X = Zelda's object slot (1).
; OUT:  on the trigger: ObjState,X = 1, ObjTimer,X = $80; Link halted at ($88, $88) facing left.
; NOTE: State 0 waits for Link's X in $70-$80 and Y = $95 (Zelda is at ($78, $88)). The prison fires
;       are not tested here. Zelda has no collision check of her own.
; ----------------------------------------------------------------------------
Zelda_Update:
    JSR Person_Draw
    LDA ObjState, X
    BNE Zelda_State1WaitForEnding

    ; State 0.
    ;
    ; If Link's X < $70 or >= $81, or Link's Y <> $95, then return.
    LDA ObjX
    CMP #$70
    BCC Zelda_Update_Return
    CMP #$81
    BCS Zelda_Update_Return
    LDA ObjY
    CMP #$95
    BNE Zelda_Update_Return

    ; Link is in front of Zelda. Go to state 1, and halt Link.
    INC ObjState, X
    LDA #$40
    STA ObjState

    ; Put Link at ($88, $88), beside Zelda, facing left (2).
    LDA #$88
    STA ObjX
    STA ObjY
    LDA #$02
    STA ObjDir

    ; Song request $06: Song_Drive treats this value as one song of its own (Zelda's song), not as
    ; the two bits $02 and $04.
    LDA #$06
    STA SongRequest

    ; State 1 is meant to wait $80 frames; in play the wait never happens (see Zelda_State1WaitForEnding).
    LDA #$80
    STA ObjTimer, X

; Shared return of Zelda_Update and Zelda_State1WaitForEnding.
Zelda_Update_Return:
    RTS

; ----------------------------------------------------------------------------
; Zelda state 1: draws Link once, then switches the game to mode $13.  The code reads Zelda's timer after
; the call that draws Link, which does not preserve X (0, 1 or 5 on return), so the timer read is not
; Zelda's and is 0: mode $13 comes one frame after the trigger, with Zelda's own timer still at $7F
; (trace, Nov 13: levels/level-9.md).
; IN:   X = Zelda's object slot.
; OUT:  when the timer read is 0: GameMode = $13, GameSubmode = 0, IsUpdatingMode = 0, Link's ObjState
;       = 0, ObjX+12 = $20, ObjX+13 = 1, tile map filled with tile $24.
; ----------------------------------------------------------------------------
Zelda_State1WaitForEnding:
    ; Link is halted, so draw him from here. Return until the timer reads 0 (X is no longer Zelda's slot).
    JSR Link_EndMoveAndDraw_ReturnToBank4
    LDA ObjTimer, X
    BNE Zelda_Update_Return

    ; Go to mode $13 (win game): its init routine runs from submode 0. A is 0 here.
    STA IsUpdatingMode
    STA GameSubmode
    STA ObjState                ; Link is no longer halted.
    LDA #$13
    STA GameMode

    ; Mode $13 begins with a closing curtain. The X entries of slots $0C and $0D hold its two
    ; moving columns: $20 (decreasing) and 1 (increasing).
    ; Fill the tile map with blank tile $24 for the background.
    LDA #$20
    STA ObjX+12
    LDA #$01
    STA ObjX+13
    LDA #$24
    STA $0A                     ; [0A] tile to fill with
    JMP Tile_FillTileMap

; ----------------------------------------------------------------------------
; Animates a prison fire and checks it against Link and his weapons; a killed fire becomes type $5D.
; IN:   X = object slot.
; NOTE: The fire does not move. It can be killed like a monster; the type change makes its death
;       count as a dead dummy's (no kill cycle step, no room kill).
; ----------------------------------------------------------------------------
FirePrison_Update:
    LDA #$06                    ; Animation counter reload: 6 frames per animation frame.
    JSR Obj_AnimateAndDrawCommon
    JSR Collision_CheckMonsterVsWeaponsAndLink

    ; Metastate 0: not dying, return. Else fall through to change the type to dead dummy.
    LDA ObjMetastate, X
    BEQ FirePrison_Update_Return

; Changes the object in slot X to type $5D (dead dummy); its dying metastate carries on.
DeadDummy_SetObjType:
    LDA #$5D
    STA ObjType, X

; Shared return of FirePrison_Update (also used by Lanmola_Update).
FirePrison_Update_Return:
    RTS
